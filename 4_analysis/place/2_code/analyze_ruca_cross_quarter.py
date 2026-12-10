"""
Analysis 10: RUCA Urban/Rural Cross-Season Transfer Penalty
-----------------------------------------------------------
Extends Analysis 09 (within-season RUCA split) to the full cross-quarter
setting using all 16 × 16 = 256 (train_quarter, test_quarter) transfer pairs.

Questions:
  Q1. Does the cross-season transfer penalty (within-season R² minus
      cross-season R²) differ by RUCA urbanicity?
      Hypothesis: Rural/SmallTown tracts suffer a larger penalty because
      seasonal crops and vegetation change the spectral signal more than
      the stable built environment of metropolitan tracts.

  Q2. Is the winter-to-summer (Q1→Q3) transfer direction more damaging for
      rural tracts than the reverse (Q3→Q1)?

  Q3. Does cross-season transfer introduce a systematic signed bias
      (over/under-prediction) that varies with urbanicity?

States: AZ, CA, OH, PA  (GA excluded — incomplete cross-quarter data)

Data source:
  uswealth-geoai/out_cross_quarter/cross_quarter_csvs/{state}/{train_qtr}/*.csv

Run from repo root:
  python Individual_States/10_ruca_cross_quarter_crossSeason/analyze_ruca_cross_quarter.py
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
SEASON_SHORT = {1: "Q1",        2: "Q2",         3: "Q3",         4: "Q4"}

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
    print(df["ruca"].value_counts().to_string())
    return df[["geoid", "ruca"]].set_index("geoid")


def load_all_cross_quarter(ruca_lookup):
    """Load all cross-quarter CSVs for all states, joined with RUCA."""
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
# Metric helpers
# ---------------------------------------------------------------------------
def _r2(y_true, y_pred):
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return np.nan
    return 1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot


def compute_r2_table(panel):
    """R², bias, RMSE per (state, train_q, train_year, test_q, test_year, ruca)."""
    rows = []
    for keys, grp in panel.groupby(
            ["state", "train_q", "train_year", "test_q", "test_year", "ruca"]):
        if len(grp) < MIN_N:
            continue
        y_true = grp["label"].values
        y_pred = grp["pred"].values
        rows.append({
            "state":      keys[0],
            "train_q":    keys[1], "train_year": keys[2],
            "test_q":     keys[3], "test_year":  keys[4],
            "ruca":       keys[5],
            "r2":         round(_r2(y_true, y_pred), 4),
            "bias":       round(float((y_pred - y_true).mean()), 4),
            "rmse":       round(float(np.sqrt(((y_pred - y_true) ** 2).mean())), 4),
            "n":          len(grp),
        })
    return pd.DataFrame(rows)


def compute_season_r2(r2_df):
    """
    Season-level 4×4 summary: average R² and bias across same-year transfer pairs,
    grouped by (state, ruca, train_q, test_q).
    Using same-year (train_year == test_year) for a clean seasonal signal.
    """
    same_year = r2_df[r2_df["train_year"] == r2_df["test_year"]].copy()
    summary = (same_year
               .groupby(["state", "ruca", "train_q", "test_q"])
               .agg(mean_r2  =("r2",   "mean"),
                    std_r2   =("r2",   "std"),
                    mean_bias=("bias", "mean"),
                    n_years  =("r2",   "count"))
               .reset_index())
    return summary


def compute_transfer_penalty(season_df):
    """
    Transfer penalty = mean diagonal R² − mean off-diagonal R²  per (state, ruca).
    Diagonal = same season (train_q == test_q).
    """
    rows = []
    for (state, ruca), grp in season_df.groupby(["state", "ruca"]):
        diag    = grp[grp["train_q"] == grp["test_q"]]["mean_r2"]
        offdiag = grp[grp["train_q"] != grp["test_q"]]["mean_r2"]
        if diag.empty or offdiag.empty:
            continue
        rows.append({
            "state":            state,
            "ruca":             ruca,
            "diagonal_r2":      round(float(diag.mean()),           4),
            "offdiag_r2":       round(float(offdiag.mean()),        4),
            "transfer_penalty": round(float(diag.mean() - offdiag.mean()), 4),
            "n_diagonal":       len(diag),
            "n_offdiag":        len(offdiag),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def _make_4x4_matrix(season_df, state, ruca, col):
    """Build a 4×4 numpy array (train_q rows × test_q cols) for one state/ruca/column."""
    sub = season_df[(season_df["state"] == state) & (season_df["ruca"] == ruca)]
    mat = np.full((4, 4), np.nan)
    for _, row in sub.iterrows():
        mat[int(row["train_q"]) - 1, int(row["test_q"]) - 1] = row[col]
    return mat


def _annotate_heatmap(ax, mat, fmt=".2f", threshold_lo=0.3, threshold_hi=0.75):
    for r in range(4):
        for c in range(4):
            val = mat[r, c]
            if np.isnan(val):
                ax.text(c, r, "—", ha="center", va="center", fontsize=9, color="#aaaaaa")
            else:
                color = "black" if threshold_lo < val < threshold_hi else "white"
                weight = "bold" if r == c else "normal"
                ax.text(c, r, f"{val:{fmt}}", ha="center", va="center",
                        fontsize=9, color=color, fontweight=weight)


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
# Plot 1: R² heatmaps per state  (1 file per state, 1×3 panels)
# ---------------------------------------------------------------------------
def plot_r2_heatmaps(season_df, out_dir):
    for state in STATES:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        fig.suptitle(
            f"{STATE_LABELS[state]}: Cross-Season R² by RUCA Category\n"
            "(row = train quarter, col = test imagery quarter; averaged across same-year pairs;\n"
            "navy box = within-season diagonal)",
            fontsize=10, fontweight="bold")
        any_panel = False
        for ax, ruca in zip(axes, RUCA_ORDER):
            mat = _make_4x4_matrix(season_df, state, ruca, "mean_r2")
            if np.all(np.isnan(mat)):
                ax.set_visible(False)
                continue
            any_panel = True
            vmin = min(0.0, float(np.nanmin(mat)))
            im = ax.imshow(mat, vmin=vmin, vmax=0.9, cmap="RdYlGn", aspect="auto")
            _annotate_heatmap(ax, mat)
            _apply_quarter_axes(ax)
            _highlight_diagonal(ax)
            ax.set_title(ruca, fontsize=10, color=RUCA_COLORS[ruca], fontweight="bold")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="R²")
        if not any_panel:
            plt.close(fig)
            continue
        fig.tight_layout()
        path = out_dir / f"ruca_r2_heatmap_{state}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Plot 2: Bias heatmaps per state  (diverging colormap)
# ---------------------------------------------------------------------------
def plot_bias_heatmaps(season_df, out_dir):
    for state in STATES:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        fig.suptitle(
            f"{STATE_LABELS[state]}: Cross-Season Signed Bias by RUCA Category\n"
            "(positive = model over-predicts wealth; averaged across same-year pairs)",
            fontsize=10, fontweight="bold")
        any_panel = False
        for ax, ruca in zip(axes, RUCA_ORDER):
            mat = _make_4x4_matrix(season_df, state, ruca, "mean_bias")
            if np.all(np.isnan(mat)):
                ax.set_visible(False)
                continue
            any_panel = True
            abs_max = max(0.1, float(np.nanmax(np.abs(mat))))
            im = ax.imshow(mat, vmin=-abs_max, vmax=abs_max, cmap="RdBu_r", aspect="auto")
            _annotate_heatmap(ax, mat, fmt="+.2f", threshold_lo=-0.1, threshold_hi=0.1)
            _apply_quarter_axes(ax)
            _highlight_diagonal(ax)
            ax.set_title(ruca, fontsize=10, color=RUCA_COLORS[ruca], fontweight="bold")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Bias (pred − label)")
        if not any_panel:
            plt.close(fig)
            continue
        fig.tight_layout()
        path = out_dir / f"ruca_bias_heatmap_{state}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Plot 3: Transfer penalty bar chart  (all states × RUCA)
# ---------------------------------------------------------------------------
def plot_transfer_penalty(penalty_df, out_dir):
    state_colors = {"az": "#1f77b4", "ca": "#ff7f0e", "oh": "#2ca02c", "pa": "#d62728"}
    x      = np.arange(len(RUCA_ORDER))
    width  = 0.2
    n_st   = len(STATES)
    offsets = np.linspace(-(n_st - 1) * width / 2, (n_st - 1) * width / 2, n_st)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, state in enumerate(STATES):
        sub  = penalty_df[penalty_df["state"] == state].set_index("ruca")
        vals = [sub.loc[r, "transfer_penalty"] if r in sub.index else np.nan
                for r in RUCA_ORDER]
        bars = ax.bar(x + offsets[i], vals, width, label=STATE_LABELS[state],
                      color=state_colors[state], alpha=0.85)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2,
                        b.get_height() + 0.004,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(RUCA_ORDER, fontsize=10)
    ax.set_ylabel("Transfer penalty  (within-season R² − cross-season R²)", fontsize=10)
    ax.set_title("Cross-Season Transfer Penalty by RUCA Category\n"
                 "Larger value = more R² lost when applying a model across seasons",
                 fontsize=11)
    ax.legend(fontsize=9, ncol=4)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "ruca_transfer_penalty.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Plot 4: Seasonal asymmetry  (Q1→Q1, Q3→Q3, Q1→Q3, Q3→Q1)
# ---------------------------------------------------------------------------
def plot_seasonal_asymmetry(season_df, out_dir):
    pairs = [
        ("Q1→Q1\n(within)", 1, 1),
        ("Q3→Q3\n(within)", 3, 3),
        ("Q1→Q3\n(W→Su)",   1, 3),
        ("Q3→Q1\n(Su→W)",   3, 1),
    ]
    n_pairs = len(pairs)
    fig, axes = plt.subplots(1, len(STATES), figsize=(4.5 * len(STATES), 5), sharey=True)

    for ax, state in zip(axes, STATES):
        x       = np.arange(n_pairs)
        width   = 0.25
        offsets = np.linspace(-0.25, 0.25, len(RUCA_ORDER))
        for i, ruca in enumerate(RUCA_ORDER):
            sub = (season_df[(season_df["state"] == state) & (season_df["ruca"] == ruca)]
                   .set_index(["train_q", "test_q"]))
            vals = []
            for _, tq, testq in pairs:
                key = (tq, testq)
                vals.append(float(sub.loc[key, "mean_r2"])
                            if key in sub.index else np.nan)
            bars = ax.bar(x + offsets[i], vals, width, label=ruca,
                          color=RUCA_COLORS[ruca], alpha=0.85)
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2,
                            b.get_height() + 0.01,
                            f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)

        ax.set_xticks(x)
        ax.set_xticklabels([p[0] for p in pairs], fontsize=8)
        ax.set_title(STATE_LABELS[state], fontsize=10, fontweight="bold")
        ax.set_ylabel("Mean R²", fontsize=9)
        ax.set_ylim(bottom=min(-0.3, 0))
        ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
        ax.grid(axis="y", alpha=0.3)
        # shade within-season bars
        for xi in [0, 1]:
            ax.axvspan(xi - 0.42, xi + 0.42, color="lightyellow", alpha=0.45, zorder=0)

    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="lower center", ncol=3,
               fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(
        "Seasonal Transfer Asymmetry by RUCA Category\n"
        "Yellow shading = within-season (diagonal); unshaded = cross-season transfer",
        fontsize=11, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "ruca_seasonal_asymmetry.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Analysis 10: RUCA Cross-Season Transfer Penalty")
    print("=" * 70)

    ruca_lookup = load_ruca()
    panel       = load_all_cross_quarter(ruca_lookup)

    print("\nComputing R² and bias per group...")
    r2_df = compute_r2_table(panel)
    r2_df.to_csv(OUT_DIR / "ruca_cross_r2_full.csv", index=False)
    print(f"Saved ruca_cross_r2_full.csv  ({len(r2_df):,} rows)")

    season_df = compute_season_r2(r2_df)
    season_df.to_csv(OUT_DIR / "ruca_cross_r2_season.csv", index=False)
    print(f"Saved ruca_cross_r2_season.csv  ({len(season_df):,} rows)")

    penalty_df = compute_transfer_penalty(season_df)
    penalty_df.to_csv(OUT_DIR / "ruca_transfer_penalty.csv", index=False)
    print(f"Saved ruca_transfer_penalty.csv")

    print("\n=== Transfer penalty summary ===")
    print(penalty_df.to_string(index=False))

    print("\nGenerating plots...")
    plot_r2_heatmaps(season_df, OUT_DIR)
    plot_bias_heatmaps(season_df, OUT_DIR)
    plot_transfer_penalty(penalty_df, OUT_DIR)
    plot_seasonal_asymmetry(season_df, OUT_DIR)

    print(f"\nDone. All outputs written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
