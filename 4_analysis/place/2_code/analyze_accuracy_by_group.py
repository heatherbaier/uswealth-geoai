"""
Analysis 13: Cross-season R² accuracy by dominant land cover class and wealth quintile.

Answers "where and when is accuracy change worst?" at two dimensions that
Analyses 10–12 could not resolve:

  (a) LAND COVER TYPE — does Q1→Q3 accuracy degradation hit cropland-dominant
      tracts harder than built-up or tree-cover tracts?

  (b) WEALTH QUINTILE — does cross-season R² loss concentrate in the poorest
      or richest tracts, or is it uniform across the wealth spectrum?

This directly extends Analysis 10 (R² by RUCA × 256 transfer pairs) using
the same 256 (train_q × train_year → test_q × test_year) combinations and
the same R²/bias/RMSE metrics — but stratified by dominant LC class and
wealth quintile instead of RUCA.

Key distinction from Analysis 12:
  Analysis 12 measures seasonal *instability* (prediction SD) from the
  within-season diagonal only. This analysis measures R² *accuracy change*
  across all 256 transfer pairs — a different and more direct measure of
  "where and when does accuracy change most."

Run from repo root or from this folder:
    python Individual_States/13_accuracy_by_lc_wealth/analyze_accuracy_by_group.py
    python Individual_States/13_accuracy_by_lc_wealth/analyze_accuracy_by_group.py --states oh pa
"""

import argparse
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
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR    = Path(__file__).resolve().parent
REPO_ROOT     = SCRIPT_DIR.parents[1]
CROSS_QTR_DIR = REPO_ROOT / "uswealth-geoai" / "out_cross_quarter" / "cross_quarter_csvs"
LC_DIR        = REPO_ROOT / "uswealth-geoai" / "data" / "land_cover"
OUT_DIR       = SCRIPT_DIR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ALL_STATES   = ["az", "ca", "oh", "pa"]
STATE_LABELS = {"az": "Arizona", "ca": "California", "oh": "Ohio", "pa": "Pennsylvania"}
STATE_COLORS = {"az": "#e6550d", "ca": "#756bb1", "oh": "#3182bd", "pa": "#31a354"}

SEASON_LABEL = {1: "Q1\n(Win)", 2: "Q2\n(Spr)", 3: "Q3\n(Sum)", 4: "Q4\n(Fall)"}
QUINTILE_DISPLAY = {
    1: "Q1\n(poorest)", 2: "Q2", 3: "Q3\n(middle)", 4: "Q4", 5: "Q5\n(richest)"
}

LC_RENAME = {
    "Tree cover":              "tree_cover",
    "Shrubland":               "shrubland",
    "Grassland":               "grassland",
    "Cropland":                "cropland",
    "Built-up":                "built_up",
    "Bare/sparse vegetation":  "bare_sparse_veg",
    "Permanent water bodies":  "water",
    "Herbaceous wetland":      "herbaceous_wetland",
    "Moss and lichen":         "moss_lichen",
    "Mangroves":               "mangroves",
}
LC_DISPLAY = {v: k for k, v in LC_RENAME.items()}

TRAIN_DIR_RE = re.compile(r"^q(\d)_(\d{4})$")
FNAME_RE     = re.compile(
    r"epoch\d+_valset_(?P<state>[a-z]+)_(?P<year>\d{4})_q(?P<quarter>[1-4])_s2",
    re.IGNORECASE,
)

MIN_N     = 15   # min tracts per R² cell (too few → unreliable R²)
MIN_DOM_N = 20   # min tracts for a dominant LC class to appear in figures

KEY_PAIRS   = [(1, 1), (3, 3), (1, 3), (3, 1)]
PAIR_LABELS = {(1,1): "Q1→Q1\n(within)", (3,3): "Q3→Q3\n(within)",
               (1,3): "Q1→Q3\n(cross)",  (3,1): "Q3→Q1\n(cross)"}
PAIR_COLORS = {(1,1): "#2171b5", (3,3): "#e6550d", (1,3): "#6baed6", (3,1): "#fdae6b"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_all_preds(states):
    """Load all 256 cross-quarter prediction CSVs for each state (no RUCA join)."""
    all_parts = []
    for state in states:
        state_dir = CROSS_QTR_DIR / state
        if not state_dir.exists():
            print(f"  Skipping {state}: {state_dir} not found")
            continue
        n_files = 0
        for train_dir in sorted(state_dir.iterdir()):
            m = TRAIN_DIR_RE.match(train_dir.name)
            if not m:
                continue
            train_q    = int(m.group(1))
            train_year = int(m.group(2))
            for csv_path in sorted(train_dir.glob("*.csv")):
                fm = FNAME_RE.search(csv_path.name)
                if not fm or fm.group("state").lower() != state:
                    continue
                test_year = int(fm.group("year"))
                test_q    = int(fm.group("quarter"))
                try:
                    df = pd.read_csv(csv_path, usecols=["name", "pred", "label"])
                except Exception as e:
                    print(f"  Warning: {csv_path.name}: {e}")
                    continue
                df["GEOID"]      = df["name"].apply(lambda p: Path(p).stem).str.zfill(11)
                df["state"]      = state
                df["train_q"]    = train_q
                df["train_year"] = train_year
                df["test_q"]     = test_q
                df["test_year"]  = test_year
                all_parts.append(
                    df[["state", "GEOID", "train_q", "train_year",
                        "test_q", "test_year", "pred", "label"]]
                )
                n_files += 1
        print(f"  {state.upper()}: {n_files} files")
    preds = pd.concat(all_parts, ignore_index=True)
    print(f"Total observations: {len(preds):,}")
    return preds


def load_lc(states):
    """Load LC fractions, rename columns, compute dominant LC class per tract."""
    parts = []
    for state in states:
        path = LC_DIR / f"lc_{state}.csv"
        if not path.exists():
            print(f"  Warning: {path} not found — LC analysis will skip {state}")
            continue
        df = pd.read_csv(path, dtype={"GEOID": str})
        df["GEOID"] = df["GEOID"].str.zfill(11)
        df = df.rename(columns={k: v for k, v in LC_RENAME.items() if k in df.columns})
        lc_cols = [c for c in df.columns if c != "GEOID"]
        df["dominant_lc"] = df[lc_cols].idxmax(axis=1)
        parts.append(df[["GEOID", "dominant_lc"]])
    lc = pd.concat(parts, ignore_index=True)
    print(f"LC data loaded: {len(lc):,} tracts")
    return lc


def assign_quintiles(preds):
    """Add wealth_quintile (1=poorest, 5=richest) using state-level label distribution."""
    unique_lbl = (
        preds[["state", "GEOID", "label"]]
        .drop_duplicates(["state", "GEOID"])
        .dropna(subset=["label"])
    )
    parts = []
    for state, grp in unique_lbl.groupby("state"):
        grp = grp.copy()
        try:
            grp["wealth_quintile"] = pd.qcut(
                grp["label"], q=5, labels=range(1, 6), duplicates="drop"
            ).astype(int)
        except ValueError as e:
            print(f"  Warning: quintile assignment failed for {state}: {e}")
            grp["wealth_quintile"] = np.nan
        parts.append(grp)
    q_map = pd.concat(parts)[["state", "GEOID", "wealth_quintile"]]
    return preds.merge(q_map, on=["state", "GEOID"], how="left")


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def _r2(y_true, y_pred):
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return np.nan
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)


def compute_r2_by_group(preds, group_col):
    """R², bias, RMSE per (state × group_val × train_q × train_year × test_q × test_year)."""
    rows = []
    keys = ["state", "train_q", "train_year", "test_q", "test_year", group_col]
    for group_keys, grp in preds.dropna(subset=[group_col]).groupby(keys):
        sub = grp.dropna(subset=["pred", "label"])
        if len(sub) < MIN_N:
            continue
        y_true = sub["label"].values
        y_pred = sub["pred"].values
        d = dict(zip(keys, group_keys))
        d.update({
            "r2":   round(_r2(y_true, y_pred), 4),
            "bias": round(float((y_pred - y_true).mean()), 4),
            "rmse": round(float(np.sqrt(((y_pred - y_true) ** 2).mean())), 4),
            "n":    len(sub),
        })
        rows.append(d)
    return pd.DataFrame(rows)


def season_average(r2_full, group_col):
    """Average R², RMSE, and bias over same-year pairs → season-level 4×4 per group."""
    same_year = r2_full[r2_full["train_year"] == r2_full["test_year"]].copy()
    return (
        same_year
        .groupby(["state", group_col, "train_q", "test_q"])
        .agg(
            mean_r2   = ("r2",   "mean"),
            std_r2    = ("r2",   "std"),
            mean_rmse = ("rmse", "mean"),
            mean_bias = ("bias", "mean"),
            n_years   = ("r2",   "count"),
            mean_n    = ("n",    "mean"),
        )
        .reset_index()
    )


def compute_transfer_penalty(r2_season, group_col):
    """
    Transfer penalty per (state × group):
      r2_penalty   = mean diagonal R² − mean off-diagonal R²  (can be inflated when
                     within-group label variance is low, e.g. middle wealth quintiles)
      rmse_penalty = mean off-diagonal RMSE − mean diagonal RMSE  (more robust, always
                     interpretable as absolute prediction error increase in wealth units)
    """
    rows = []
    for (state, grp_val), grp in r2_season.groupby(["state", group_col]):
        diag    = grp[grp["train_q"] == grp["test_q"]]
        offdiag = grp[grp["train_q"] != grp["test_q"]]
        if diag.empty or offdiag.empty:
            continue
        rows.append({
            "state":             state,
            group_col:           grp_val,
            "within_season_r2":  round(float(diag["mean_r2"].mean()),             4),
            "cross_season_r2":   round(float(offdiag["mean_r2"].mean()),           4),
            "r2_penalty":        round(float(diag["mean_r2"].mean()
                                             - offdiag["mean_r2"].mean()),         4),
            "within_season_rmse": round(float(diag["mean_rmse"].mean()),           4),
            "cross_season_rmse":  round(float(offdiag["mean_rmse"].mean()),        4),
            "rmse_penalty":       round(float(offdiag["mean_rmse"].mean()
                                              - diag["mean_rmse"].mean()),         4),
            "n_diagonal":        len(diag),
            "n_offdiag":         len(offdiag),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot helpers (shared with both LC and quintile analyses)
# ---------------------------------------------------------------------------
def _make_4x4_matrix(season_df, state, group_col, group_val):
    sub = season_df[
        (season_df["state"] == state) & (season_df[group_col] == group_val)
    ]
    mat = np.full((4, 4), np.nan)
    for _, row in sub.iterrows():
        mat[int(row["train_q"]) - 1, int(row["test_q"]) - 1] = row["mean_r2"]
    return mat


def _annotate_heatmap(ax, mat, fmt=".2f", lo=0.3, hi=0.75):
    for r in range(4):
        for c in range(4):
            val = mat[r, c]
            if np.isnan(val):
                ax.text(c, r, "—", ha="center", va="center", fontsize=8, color="#aaaaaa")
            else:
                color  = "black" if lo < val < hi else "white"
                weight = "bold" if r == c else "normal"
                ax.text(c, r, f"{val:{fmt}}", ha="center", va="center",
                        fontsize=8, color=color, fontweight=weight)


def _highlight_diagonal(ax):
    for i in range(4):
        ax.add_patch(plt.Rectangle(
            (i - 0.5, i - 0.5), 1, 1,
            fill=False, edgecolor="navy", linewidth=2.0, zorder=5))


def _apply_quarter_axes(ax):
    labels = [SEASON_LABEL[i] for i in range(1, 5)]
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=7)
    ax.set_yticks(range(4)); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Test quarter", fontsize=8)
    ax.set_ylabel("Train quarter", fontsize=8)


# ---------------------------------------------------------------------------
# Plot 1: R² heatmaps per state  (by LC class or by wealth quintile)
# ---------------------------------------------------------------------------
def plot_r2_heatmaps(r2_season, group_col, states, out_dir, suffix):
    """One figure per state; one panel per group value with ≥ MIN_DOM_N mean tracts."""
    for state in states:
        sub = r2_season[r2_season["state"] == state]
        if sub.empty:
            continue

        # Identify group values with enough mean_n (track-mean per group)
        mean_n = sub.groupby(group_col)["mean_n"].mean()
        valid_groups = mean_n[mean_n >= MIN_DOM_N].index.tolist()
        if not valid_groups:
            print(f"  {state.upper()}: no groups with n≥{MIN_DOM_N} for {suffix} heatmap")
            continue

        # Sort: for LC → by mean_n descending; for quintile → ascending order
        if group_col == "dominant_lc":
            valid_groups = sorted(valid_groups, key=lambda g: -mean_n[g])
        else:
            valid_groups = sorted(valid_groups)

        n_panels = len(valid_groups)
        fig, axes = plt.subplots(1, n_panels, figsize=(2.8 * n_panels, 4.5),
                                 squeeze=False)
        axes = axes[0]

        title_map = {
            "dominant_lc":    "Dominant Land Cover Class",
            "wealth_quintile": "Wealth Quintile",
        }
        fig.suptitle(
            f"{STATE_LABELS[state]}: Cross-Season R² by {title_map[group_col]}\n"
            "(row = train quarter, col = test quarter; averaged across same-year pairs;\n"
            "navy box = within-season diagonal)",
            fontsize=9, fontweight="bold",
        )

        for ax, grp_val in zip(axes, valid_groups):
            mat = _make_4x4_matrix(r2_season, state, group_col, grp_val)
            if np.all(np.isnan(mat)):
                ax.set_visible(False)
                continue

            vmin = min(0.0, float(np.nanmin(mat)))
            im   = ax.imshow(mat, vmin=vmin, vmax=0.9, cmap="RdYlGn", aspect="auto")
            _annotate_heatmap(ax, mat)
            _apply_quarter_axes(ax)
            _highlight_diagonal(ax)

            if group_col == "dominant_lc":
                panel_title = LC_DISPLAY.get(grp_val, grp_val)
                n_note      = f"(n≈{int(mean_n[grp_val])})"
            else:
                panel_title = QUINTILE_DISPLAY.get(grp_val, str(grp_val))
                n_note      = f"(n≈{int(mean_n[grp_val])})"

            ax.set_title(f"{panel_title}\n{n_note}", fontsize=8, fontweight="bold")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="R²")

        fig.tight_layout()
        path = out_dir / f"r2_heatmap_{suffix}_{state}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Plot 2: Transfer penalty bar chart  (by LC class or quintile)
# ---------------------------------------------------------------------------
def plot_transfer_penalty_chart(penalty_df, group_col, states, out_dir, suffix,
                                metric="r2_penalty"):
    """
    Grouped bar chart: X = group value, bars = one per state, Y = transfer penalty.
    metric: 'r2_penalty' or 'rmse_penalty'
    """
    all_groups = sorted(penalty_df[group_col].dropna().unique())
    if not all_groups or metric not in penalty_df.columns:
        return

    n_groups  = len(all_groups)
    n_states  = len(states)
    width     = 0.8 / n_states
    offsets   = np.linspace(-(n_states - 1) * width / 2, (n_states - 1) * width / 2, n_states)
    x         = np.arange(n_groups)

    fig, ax = plt.subplots(figsize=(max(8, 2.0 * n_groups), 5))
    for i, state in enumerate(states):
        sub  = penalty_df[penalty_df["state"] == state].set_index(group_col)
        vals = [float(sub.loc[g, metric]) if g in sub.index else np.nan
                for g in all_groups]
        bars = ax.bar(x + offsets[i], vals, width, label=STATE_LABELS[state],
                      color=STATE_COLORS[state], alpha=0.85)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2,
                        b.get_height() + 0.004,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=6.5)

    if group_col == "dominant_lc":
        xlabels = [LC_DISPLAY.get(g, g) for g in all_groups]
        title   = "Cross-Season Transfer Penalty by Dominant Land Cover Class"
    else:
        xlabels = [QUINTILE_DISPLAY.get(g, str(g)).replace("\n", " ") for g in all_groups]
        title   = "Cross-Season Transfer Penalty by Wealth Quintile"

    if metric == "r2_penalty":
        ylabel = "R² penalty  (within-season R² − cross-season R²)"
        title += "\nLarger value = more R² lost when applying a model across seasons"
    else:
        ylabel = "RMSE penalty  (cross-season RMSE − within-season RMSE, wealth units)"
        title += "\nLarger value = higher prediction error when applying across seasons"

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=9, ncol=n_states)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fname = f"transfer_penalty_{suffix}.png" if metric == "r2_penalty" else \
            f"transfer_penalty_{suffix}_rmse.png"
    path = out_dir / fname
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Plot 3: Seasonal asymmetry  (4 key transfer pairs per state per group)
# ---------------------------------------------------------------------------
def plot_seasonal_asymmetry(r2_season, group_col, states, out_dir, suffix):
    """
    1×4 panels (one per state). X = group values; 4 bars per X (key transfer pairs).
    Within-season pairs use darker colors; cross-season pairs use lighter colors.
    """
    all_groups = sorted(r2_season[group_col].dropna().unique())
    if not all_groups:
        return

    n_groups = len(all_groups)
    n_pairs  = len(KEY_PAIRS)
    width    = 0.8 / n_pairs
    offsets  = np.linspace(-(n_pairs - 1) * width / 2, (n_pairs - 1) * width / 2, n_pairs)
    x        = np.arange(n_groups)

    fig, axes = plt.subplots(1, len(states), figsize=(4.5 * len(states), 5), sharey=True)
    if len(states) == 1:
        axes = [axes]

    for ax, state in zip(axes, states):
        sub = r2_season[r2_season["state"] == state]
        for j, (tq, esq) in enumerate(KEY_PAIRS):
            pair_sub = sub[(sub["train_q"] == tq) & (sub["test_q"] == esq)]
            vals = []
            for g in all_groups:
                row = pair_sub[pair_sub[group_col] == g]
                vals.append(float(row["mean_r2"].iloc[0]) if len(row) > 0 else np.nan)
            bars = ax.bar(x + offsets[j], vals, width, label=PAIR_LABELS[(tq, esq)],
                          color=PAIR_COLORS[(tq, esq)], alpha=0.85)
            # lighter hatch for cross-season pairs
            if (tq, esq) in [(1, 3), (3, 1)]:
                for b in bars:
                    b.set_hatch("//")
                    b.set_edgecolor("white")

        ax.set_title(f"{STATE_LABELS[state]}", fontsize=10, fontweight="bold")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.grid(axis="y", alpha=0.3)
        ax.set_xticks(x)

        if group_col == "dominant_lc":
            xlabels = [LC_DISPLAY.get(g, g) for g in all_groups]
        else:
            xlabels = [QUINTILE_DISPLAY.get(g, str(g)).replace("\n", " ") for g in all_groups]
        ax.set_xticklabels(xlabels, fontsize=8, rotation=20, ha="right")
        ax.set_ylabel("Mean R²", fontsize=9)

    # shared legend on first axis
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels, fontsize=8, ncol=2, loc="upper left")

    title_map = {
        "dominant_lc":    "Seasonal Asymmetry in R² by Dominant Land Cover Class",
        "wealth_quintile": "Seasonal Asymmetry in R² by Wealth Quintile",
    }
    fig.suptitle(
        title_map[group_col] + "\n"
        "Solid = within-season (Q1→Q1, Q3→Q3); hatched = cross-season (Q1→Q3, Q3→Q1)",
        fontsize=10, fontweight="bold",
    )
    fig.tight_layout()
    path = out_dir / f"seasonal_asymmetry_{suffix}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------
def print_summary(penalty_df, group_col, label):
    print(f"\n--- Transfer Penalty Summary: {label} ---")
    for metric, col in [("R² penalty (within−cross)", "r2_penalty"),
                        ("RMSE penalty (cross−within, wealth units)", "rmse_penalty")]:
        if col not in penalty_df.columns:
            continue
        print(f"\n  {metric}:")
        pivot = penalty_df.pivot(index=group_col, columns="state", values=col)
        if group_col == "dominant_lc":
            pivot.index = [LC_DISPLAY.get(i, i) for i in pivot.index]
        print(pivot.to_string(float_format=lambda x: f"{x:.3f}"))
        pooled = penalty_df.groupby(group_col)[col].mean()
        if group_col == "dominant_lc":
            pooled.index = [LC_DISPLAY.get(i, i) for i in pooled.index]
        print(f"  Pooled mean: " + ", ".join(
            f"{k}: {v:.3f}" for k, v in
            pooled.sort_values(ascending=(col == "rmse_penalty")).items()
        ))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", nargs="+", default=ALL_STATES,
                        help="States to analyze (default: az ca oh pa)")
    parser.add_argument("--min-n", type=int, default=MIN_N,
                        help=f"Min tracts per R² cell (default: {MIN_N})")
    args = parser.parse_args()

    states = [s.lower() for s in args.states]
    out    = OUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load all predictions
    # ------------------------------------------------------------------
    print("\n=== Loading predictions (all 256 transfer pairs) ===")
    preds = load_all_preds(states)

    # ------------------------------------------------------------------
    # 2. Join LC dominant class
    # ------------------------------------------------------------------
    print("\n=== Loading land cover data ===")
    lc    = load_lc(states)
    preds = preds.merge(lc, on="GEOID", how="left")
    n_lc  = preds["dominant_lc"].notna().sum()
    print(f"LC joined: {n_lc:,} / {len(preds):,} observations have dominant_lc")

    # ------------------------------------------------------------------
    # 3. Assign wealth quintiles
    # ------------------------------------------------------------------
    print("\n=== Assigning wealth quintiles ===")
    preds = assign_quintiles(preds)
    n_q   = preds["wealth_quintile"].notna().sum()
    print(f"Wealth quintile assigned: {n_q:,} / {len(preds):,} observations")

    # ------------------------------------------------------------------
    # 4. R² by dominant LC class
    # ------------------------------------------------------------------
    print("\n=== Computing R² by dominant LC class ===")
    r2_lc_full = compute_r2_by_group(preds, "dominant_lc")
    print(f"  {len(r2_lc_full):,} group × transfer-pair cells")
    r2_lc_full.to_csv(out / "r2_lc_full.csv", index=False)
    print(f"Saved r2_lc_full.csv")

    r2_lc_season = season_average(r2_lc_full, "dominant_lc")
    r2_lc_season.to_csv(out / "r2_lc_season.csv", index=False)
    print(f"Saved r2_lc_season.csv")

    penalty_lc = compute_transfer_penalty(r2_lc_season, "dominant_lc")
    penalty_lc.to_csv(out / "transfer_penalty_lc.csv", index=False)
    print(f"Saved transfer_penalty_lc.csv")

    # ------------------------------------------------------------------
    # 5. R² by wealth quintile
    # ------------------------------------------------------------------
    print("\n=== Computing R² by wealth quintile ===")
    r2_q_full = compute_r2_by_group(preds, "wealth_quintile")
    print(f"  {len(r2_q_full):,} group × transfer-pair cells")
    r2_q_full.to_csv(out / "r2_quintile_full.csv", index=False)
    print(f"Saved r2_quintile_full.csv")

    r2_q_season = season_average(r2_q_full, "wealth_quintile")
    r2_q_season.to_csv(out / "r2_quintile_season.csv", index=False)
    print(f"Saved r2_quintile_season.csv")

    penalty_q = compute_transfer_penalty(r2_q_season, "wealth_quintile")
    penalty_q.to_csv(out / "transfer_penalty_quintile.csv", index=False)
    print(f"Saved transfer_penalty_quintile.csv")

    # ------------------------------------------------------------------
    # 6. Figures: LC class
    # ------------------------------------------------------------------
    print("\n=== Generating figures: LC class ===")
    plot_r2_heatmaps(r2_lc_season, "dominant_lc", states, out, suffix="lc")
    plot_transfer_penalty_chart(penalty_lc, "dominant_lc", states, out, suffix="lc")
    plot_seasonal_asymmetry(r2_lc_season, "dominant_lc", states, out, suffix="lc")

    # ------------------------------------------------------------------
    # 7. Figures: wealth quintile
    # ------------------------------------------------------------------
    print("\n=== Generating figures: wealth quintile ===")
    plot_r2_heatmaps(r2_q_season, "wealth_quintile", states, out, suffix="quintile")
    # R² penalty (may be inflated for middle quintiles due to restricted within-group variance)
    plot_transfer_penalty_chart(penalty_q, "wealth_quintile", states, out,
                                suffix="quintile", metric="r2_penalty")
    # RMSE penalty (more robust: not affected by restricted within-quintile label range)
    plot_transfer_penalty_chart(penalty_q, "wealth_quintile", states, out,
                                suffix="quintile", metric="rmse_penalty")
    plot_seasonal_asymmetry(r2_q_season, "wealth_quintile", states, out, suffix="quintile")

    # ------------------------------------------------------------------
    # 8. Summary tables
    # ------------------------------------------------------------------
    print_summary(penalty_lc, "dominant_lc", "Land Cover Class")
    print_summary(penalty_q,  "wealth_quintile", "Wealth Quintile")

    print("\nDone.")


if __name__ == "__main__":
    main()
