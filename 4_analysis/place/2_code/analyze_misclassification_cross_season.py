"""
Analysis 11: Quintile Misclassification in Cross-Season Transfer
----------------------------------------------------------------
Extends Analysis 03 (within-season quintile misclassification) to the
cross-quarter setting.  For each of the 16 × 16 = 256 (train_quarter,
test_quarter) transfer pairs the script asks:

  Q1. Does the gross misclassification rate (|pred_quintile − true_quintile| > 1)
      increase for cross-season transfers relative to within-season transfers?
      Hypothesis: Off-diagonal transfers are noisier and push more tracts
      across the wrong quintile boundary.

  Q2. Is the misclassification penalty larger for Rural/SmallTown tracts than
      Metropolitan tracts when crossing seasons?
      Hypothesis: Rural tracts' wealth signal is more spectral-season-dependent,
      so cross-season models assign wrong quintiles more often there.

  Q3. Does cross-season transfer introduce a systematic directional error —
      e.g., does applying a winter-trained model to summer imagery cause
      the model to over-predict wealth (positive directional bias) in rural tracts
      due to summer vegetation inflating the spectral signal?

States: AZ, CA, OH, PA  (GA excluded — incomplete cross-quarter data)

Data source:
  uswealth-geoai/out_cross_quarter/cross_quarter_csvs/{state}/{train_qtr}/*.csv

Quintile assignment: state-level bins derived from the pooled label distribution
across all test tracts for that state (consistent across all transfer pairs).

Run from repo root:
  python Individual_States/11_misclassification_crossSeason/analyze_misclassification_cross_season.py
"""

import re
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
SCRIPT_DIR    = Path(__file__).resolve().parent
REPO_ROOT     = SCRIPT_DIR.parents[1]
CROSS_QTR_DIR = REPO_ROOT / "uswealth-geoai" / "out_cross_quarter" / "cross_quarter_csvs"
RUCA_CSV      = REPO_ROOT / "Individual_States" / "data" / "ruca_2010_tract_crosswalk_usda_ers.csv"
OUT_DIR       = SCRIPT_DIR

STATES       = ["az", "ca", "oh", "pa"]
STATE_LABELS = {"az": "Arizona", "ca": "California", "oh": "Ohio", "pa": "Pennsylvania"}

RUCA_REMAP = {
    "Metropolitan": "Metropolitan",
    "Micropolitan": "Micropolitan",
    "Rural":        "Rural/SmallTown",
    "SmallTown":    "Rural/SmallTown",
}
RUCA_ORDER  = ["Metropolitan", "Micropolitan", "Rural/SmallTown"]
RUCA_COLORS = {
    "Metropolitan":    "#2171b5",
    "Micropolitan":    "#74c476",
    "Rural/SmallTown": "#e6550d",
}

SEASON_LABEL = {1: "Q1\n(Win)", 2: "Q2\n(Spr)", 3: "Q3\n(Sum)", 4: "Q4\n(Fall)"}

TRAIN_DIR_RE = re.compile(r"^q(\d)_(\d{4})$")
FNAME_RE     = re.compile(
    r"epoch\d+_valset_(?P<state>[a-z]+)_(?P<year>\d{4})_q(?P<quarter>[1-4])_s2",
    re.IGNORECASE,
)
MIN_N = 5


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_ruca():
    df = pd.read_csv(RUCA_CSV, dtype={"geoid": str})
    df["geoid"] = df["geoid"].str.zfill(11)
    df["ruca"]  = df["ruca_category_usda_ers_2010"].map(RUCA_REMAP)
    df = df[df["ruca"].notna()].copy()
    print(f"RUCA loaded: {len(df):,} tracts")
    return df[["geoid", "ruca"]].set_index("geoid")


def load_all_cross_quarter(ruca_lookup):
    all_parts = []
    for state in STATES:
        state_dir = CROSS_QTR_DIR / state
        if not state_dir.exists():
            print(f"  Skipping {state}: {state_dir} not found")
            continue
        n_files = 0
        for train_dir in sorted(state_dir.iterdir()):
            m_dir = TRAIN_DIR_RE.match(train_dir.name)
            if not m_dir:
                continue
            train_q    = int(m_dir.group(1))
            train_year = int(m_dir.group(2))
            for csv_path in sorted(train_dir.glob("*.csv")):
                m_file = FNAME_RE.search(csv_path.name)
                if not m_file or m_file.group("state").lower() != state:
                    continue
                test_year = int(m_file.group("year"))
                test_q    = int(m_file.group("quarter"))
                try:
                    df = pd.read_csv(csv_path, usecols=["name", "pred", "label"])
                except Exception as e:
                    print(f"  Warning: could not read {csv_path.name}: {e}")
                    continue
                df["geoid"] = df["name"].apply(lambda p: Path(p).stem).str.zfill(11)
                df = df.merge(ruca_lookup, left_on="geoid", right_index=True, how="left")
                df = df.dropna(subset=["pred", "label", "ruca"])
                df["state"]      = state
                df["train_q"]    = train_q
                df["train_year"] = train_year
                df["test_q"]     = test_q
                df["test_year"]  = test_year
                all_parts.append(
                    df[["state", "train_q", "train_year", "test_q", "test_year",
                         "geoid", "pred", "label", "ruca"]]
                )
                n_files += 1
        print(f"  {state.upper()}: loaded {n_files} cross-quarter files")

    panel = pd.concat(all_parts, ignore_index=True)
    print(f"\nTotal observations: {len(panel):,}")
    return panel


# ---------------------------------------------------------------------------
# Quintile assignment
# ---------------------------------------------------------------------------
def build_state_quintile_bins(panel):
    """
    For each state, derive quintile bins from the pooled label distribution
    across all unique (geoid, test_q, test_year) combinations.  Using the
    same bins for every transfer pair keeps quintile comparisons consistent.
    """
    bins_by_state = {}
    for state in STATES:
        sub = panel[panel["state"] == state].drop_duplicates(
            subset=["geoid", "test_q", "test_year"])
        if sub.empty:
            continue
        _, bins = pd.qcut(sub["label"], q=5, retbins=True, duplicates="drop")
        bins_by_state[state] = bins
        print(f"  {state.upper()}: quintile bins from {len(sub):,} unique (tract × test_qtr) rows")
    return bins_by_state


def assign_quintiles(panel, bins_by_state):
    """Add true_q and pred_q columns using per-state bins."""
    parts = []
    for state, grp in panel.groupby("state"):
        if state not in bins_by_state:
            continue
        bins = bins_by_state[state]
        grp = grp.copy()
        grp["true_q"] = pd.cut(grp["label"], bins=bins,
                                labels=False, include_lowest=True) + 1
        grp["pred_q"] = pd.cut(grp["pred"],  bins=bins,
                                labels=False, include_lowest=True) + 1
        parts.append(grp)
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------
def compute_misclass_table(panel):
    """
    Per (state, train_q, train_year, test_q, test_year, ruca):
      - gross_misclass: fraction with |pred_q - true_q| > 1
      - mean_direction: mean(pred_q - true_q); positive = over-predict wealth
      - n: tract count
    """
    df = panel.dropna(subset=["true_q", "pred_q"]).copy()
    df["gross_error"]  = (df["pred_q"] - df["true_q"]).abs() > 1
    df["direction"]    = df["pred_q"] - df["true_q"]

    rows = []
    for keys, grp in df.groupby(
            ["state", "train_q", "train_year", "test_q", "test_year", "ruca"]):
        if len(grp) < MIN_N:
            continue
        rows.append({
            "state":      keys[0],
            "train_q":    keys[1], "train_year": keys[2],
            "test_q":     keys[3], "test_year":  keys[4],
            "ruca":       keys[5],
            "gross_misclass":  round(float(grp["gross_error"].mean()), 4),
            "mean_direction":  round(float(grp["direction"].mean()),   4),
            "n":               len(grp),
        })
    return pd.DataFrame(rows)


def compute_season_misclass(mc_df):
    """Season-averaged (same-year pairs) per (state, ruca, train_q, test_q)."""
    same_year = mc_df[mc_df["train_year"] == mc_df["test_year"]].copy()
    return (same_year
            .groupby(["state", "ruca", "train_q", "test_q"])
            .agg(mean_gross_misclass=("gross_misclass", "mean"),
                 std_gross_misclass =("gross_misclass", "std"),
                 mean_direction     =("mean_direction", "mean"),
                 n_years            =("gross_misclass", "count"))
            .reset_index())


def compute_diag_vs_offdiag(season_mc):
    """
    Within-season (diagonal) vs cross-season (off-diagonal) mean gross
    misclassification per (state, ruca).
    """
    rows = []
    for (state, ruca), grp in season_mc.groupby(["state", "ruca"]):
        diag    = grp[grp["train_q"] == grp["test_q"]]["mean_gross_misclass"]
        offdiag = grp[grp["train_q"] != grp["test_q"]]["mean_gross_misclass"]
        if diag.empty or offdiag.empty:
            continue
        rows.append({
            "state":            state,
            "ruca":             ruca,
            "within_season":    round(float(diag.mean()),    4),
            "cross_season":     round(float(offdiag.mean()), 4),
            "added_misclass":   round(float(offdiag.mean() - diag.mean()), 4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting helpers (shared with Analysis 10 style)
# ---------------------------------------------------------------------------
def _make_4x4_matrix(season_mc, state, ruca, col):
    sub = season_mc[(season_mc["state"] == state) & (season_mc["ruca"] == ruca)]
    mat = np.full((4, 4), np.nan)
    for _, row in sub.iterrows():
        mat[int(row["train_q"]) - 1, int(row["test_q"]) - 1] = row[col]
    return mat


def _highlight_diagonal(ax):
    for i in range(4):
        ax.add_patch(plt.Rectangle(
            (i - 0.5, i - 0.5), 1, 1,
            fill=False, edgecolor="navy", linewidth=2.0, zorder=5))


def _apply_quarter_axes(ax):
    labels = [SEASON_LABEL[i] for i in range(1, 5)]
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Test quarter (imagery season)", fontsize=9)
    ax.set_ylabel("Train quarter (model season)", fontsize=9)


# ---------------------------------------------------------------------------
# Plot 1: Gross misclassification heatmaps per state  (1×3 panels)
# ---------------------------------------------------------------------------
def plot_misclass_heatmaps(season_mc, out_dir):
    for state in STATES:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        fig.suptitle(
            f"{STATE_LABELS[state]}: Cross-Season Gross Misclassification Rate by RUCA\n"
            "(gross error = |pred quintile − true quintile| > 1; "
            "navy box = within-season diagonal)",
            fontsize=10, fontweight="bold")
        any_panel = False
        for ax, ruca in zip(axes, RUCA_ORDER):
            mat = _make_4x4_matrix(season_mc, state, ruca, "mean_gross_misclass")
            if np.all(np.isnan(mat)):
                ax.set_visible(False)
                continue
            any_panel = True
            im = ax.imshow(mat, vmin=0.0, vmax=min(0.6, float(np.nanmax(mat)) + 0.05),
                           cmap="YlOrRd", aspect="auto")
            for r in range(4):
                for c in range(4):
                    val = mat[r, c]
                    if np.isnan(val):
                        ax.text(c, r, "—", ha="center", va="center",
                                fontsize=9, color="#aaaaaa")
                    else:
                        color  = "white" if val > 0.35 else "black"
                        weight = "bold" if r == c else "normal"
                        ax.text(c, r, f"{val:.1%}", ha="center", va="center",
                                fontsize=9, color=color, fontweight=weight)
            _apply_quarter_axes(ax)
            _highlight_diagonal(ax)
            ax.set_title(ruca, fontsize=10, color=RUCA_COLORS[ruca], fontweight="bold")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                         format=plt.matplotlib.ticker.PercentFormatter(1.0),
                         label="Gross misclassification rate")
        if not any_panel:
            plt.close(fig)
            continue
        fig.tight_layout()
        path = out_dir / f"misclass_heatmap_{state}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Plot 2: Within-season vs cross-season misclassification  (bar chart)
# ---------------------------------------------------------------------------
def plot_diag_vs_offdiag(summary_df, out_dir):
    state_colors = {"az": "#1f77b4", "ca": "#ff7f0e", "oh": "#2ca02c", "pa": "#d62728"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, col, label in [
            (axes[0], "within_season",  "Within-Season (diagonal)"),
            (axes[1], "cross_season",   "Cross-Season (off-diagonal)")]:
        x      = np.arange(len(RUCA_ORDER))
        width  = 0.2
        n_st   = len(STATES)
        offsets = np.linspace(-(n_st - 1) * width / 2, (n_st - 1) * width / 2, n_st)
        for i, state in enumerate(STATES):
            sub  = summary_df[summary_df["state"] == state].set_index("ruca")
            vals = [sub.loc[r, col] if r in sub.index else np.nan for r in RUCA_ORDER]
            ax.bar(x + offsets[i], vals, width, label=STATE_LABELS[state],
                   color=state_colors[state], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(RUCA_ORDER, fontsize=9)
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel("Mean gross misclassification rate", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, ncol=2)

    fig.suptitle(
        "Within-Season vs Cross-Season Gross Misclassification Rate by RUCA Category\n"
        "Hypothesis: cross-season penalty is larger for Rural/SmallTown tracts",
        fontsize=11)
    fig.tight_layout()
    path = out_dir / "misclass_within_vs_cross.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Plot 3: Directional error for key transfer pairs
# ---------------------------------------------------------------------------
def plot_direction_key_pairs(season_mc, out_dir):
    """
    For Q1→Q1, Q3→Q3, Q1→Q3, Q3→Q1: mean directional error
    (pred_quintile − true_quintile) by RUCA × state.
    Positive = model systematically over-predicts wealth quintile.
    """
    pairs = [
        ("Q1→Q1\n(within)",  1, 1),
        ("Q3→Q3\n(within)",  3, 3),
        ("Q1→Q3\n(W→Su)",    1, 3),
        ("Q3→Q1\n(Su→W)",    3, 1),
    ]
    fig, axes = plt.subplots(1, len(STATES), figsize=(4.5 * len(STATES), 5), sharey=True)

    for ax, state in zip(axes, STATES):
        x       = np.arange(len(pairs))
        width   = 0.25
        offsets = np.linspace(-0.25, 0.25, len(RUCA_ORDER))
        for i, ruca in enumerate(RUCA_ORDER):
            sub = (season_mc[(season_mc["state"] == state) &
                             (season_mc["ruca"] == ruca)]
                   .set_index(["train_q", "test_q"]))
            vals = []
            for _, tq, testq in pairs:
                key = (tq, testq)
                vals.append(float(sub.loc[key, "mean_direction"])
                            if key in sub.index else np.nan)
            ax.bar(x + offsets[i], vals, width, label=ruca,
                   color=RUCA_COLORS[ruca], alpha=0.85)
            for j, v in enumerate(vals):
                if not np.isnan(v):
                    ax.text(x[j] + offsets[i],
                            v + (0.01 if v >= 0 else -0.03),
                            f"{v:+.2f}", ha="center", va="bottom", fontsize=6.5)

        ax.set_xticks(x)
        ax.set_xticklabels([p[0] for p in pairs], fontsize=8)
        ax.set_title(STATE_LABELS[state], fontsize=10, fontweight="bold")
        ax.set_ylabel("Mean directional error\n(pred quintile − true quintile)", fontsize=8)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.grid(axis="y", alpha=0.3)
        # shade within-season bars
        for xi in [0, 1]:
            ax.axvspan(xi - 0.42, xi + 0.42, color="lightyellow", alpha=0.45, zorder=0)

    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="lower center", ncol=3,
               fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(
        "Directional Misclassification Error by RUCA Category\n"
        "Positive = model over-predicts wealth quintile; "
        "yellow shading = within-season",
        fontsize=11, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "misclass_direction_key_pairs.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Analysis 11: Quintile Misclassification in Cross-Season Transfer")
    print("=" * 70)

    ruca_lookup = load_ruca()
    panel       = load_all_cross_quarter(ruca_lookup)

    print("\nBuilding per-state quintile bins...")
    bins_by_state = build_state_quintile_bins(panel)
    panel = assign_quintiles(panel, bins_by_state)

    print("\nComputing misclassification per group...")
    mc_df = compute_misclass_table(panel)
    mc_df.to_csv(OUT_DIR / "misclass_cross_full.csv", index=False)
    print(f"Saved misclass_cross_full.csv  ({len(mc_df):,} rows)")

    season_mc = compute_season_misclass(mc_df)
    season_mc.to_csv(OUT_DIR / "misclass_cross_season.csv", index=False)
    print(f"Saved misclass_cross_season.csv  ({len(season_mc):,} rows)")

    summary_df = compute_diag_vs_offdiag(season_mc)
    summary_df.to_csv(OUT_DIR / "misclass_summary.csv", index=False)
    print(f"Saved misclass_summary.csv")

    print("\n=== Within-season vs cross-season misclassification ===")
    print(summary_df.to_string(index=False))

    print("\nGenerating plots...")
    plot_misclass_heatmaps(season_mc, OUT_DIR)
    plot_diag_vs_offdiag(summary_df, OUT_DIR)
    plot_direction_key_pairs(season_mc, OUT_DIR)

    print(f"\nDone. All outputs written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
