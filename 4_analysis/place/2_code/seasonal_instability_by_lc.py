"""
Analysis 12b: Seasonal instability of wealth predictions across all land cover types.

Uses the same per-tract seasonal instability measure as Analysis 12a
(SD of quarter-mean predictions) and examines ALL ESA WorldCover land cover
classes — not just agricultural ones — to determine which landscape types
are associated with higher or lower seasonal prediction variance.

The RUCA confound: cropland correlates with rural tracts (which Analyses 10–11
show are more seasonally unstable). This script addresses it by running
correlations and OLS both on the full sample AND restricted to Metropolitan
tracts only, where rural-ness cannot explain the LC effect.

Analyses:
  1. Pearson r(lc_class, seasonal_std) for every LC class, per state + pooled.
  2. Same correlations stratified by RUCA category.
  3. OLS: seasonal_std ~ all LC classes minus reference, per state (full + metro-only).
  4. Summary heatmap: r values for all classes × states in one figure.
  5. Per-state scatter grid: one panel per LC class (all classes shown).
  6. Dominant-class analysis: group tracts by which LC class has the highest
     fraction, compare mean instability across landscape types.

Outputs:
  instability_lc_corr.csv           Pearson r per LC class × state/pooled
  instability_lc_corr_by_ruca.csv   Pearson r per LC class × state × RUCA
  instability_lc_ols.csv            OLS coefficients, full + metro-only
  instability_lc_corr_heatmap.png   heatmap: r values (all classes × all states)
  instability_lc_scatter_{state}.png  per-state grid of all LC class scatter plots
  instability_by_dominant_lc.png    boxplot by dominant LC class

Usage:
    python Individual_States/12_lc_analysis/seasonal_instability_by_lc.py
    python Individual_States/12_lc_analysis/seasonal_instability_by_lc.py --states oh pa
"""

import argparse
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore", category=scipy_stats.ConstantInputWarning
                         if hasattr(scipy_stats, "ConstantInputWarning") else UserWarning)

# ---------------------------------------------------------------------------
SCRIPT_DIR    = Path(__file__).resolve().parent
REPO_ROOT     = SCRIPT_DIR.parents[1]
CROSS_QTR_DIR = REPO_ROOT / "uswealth-geoai" / "out_cross_quarter" / "cross_quarter_csvs"
LC_DIR        = REPO_ROOT / "uswealth-geoai" / "data" / "land_cover"
RUCA_CSV      = REPO_ROOT / "Individual_States" / "data" / "ruca_2010_tract_crosswalk_usda_ers.csv"
OUT_DIR       = SCRIPT_DIR

STATES        = ["az", "ca", "oh", "pa"]
STATE_LABELS  = {"az": "Arizona", "ca": "California", "oh": "Ohio", "pa": "Pennsylvania"}
RUCA_ORDER    = ["Metropolitan", "Micropolitan", "Rural/SmallTown"]
MIN_OLS_STD   = 0.005   # skip LC class in OLS if std < this (avoids huge coefficients for near-zero classes)
MIN_OLS_MEAN  = 0.005   # skip LC class in OLS if mean < this (class essentially absent from state)
MIN_DOM_N     = 10      # minimum tracts for a dominant-class group to appear in boxplot

TRAIN_DIR_RE  = re.compile(r"^q(\d)_(\d{4})$")
FNAME_RE      = re.compile(
    r"epoch\d+_valset_(?P<state>[a-z]+)_(?P<year>\d{4})_q(?P<quarter>[1-4])_s2",
    re.IGNORECASE,
)


def normalize_geoid(x) -> str:
    return str(x).strip().lstrip("0").zfill(11)


def snake_case(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", name.strip()).strip("_").lower()


# ---------------------------------------------------------------------------
def load_diagonal_preds(cross_qtr_dir: Path, states: list) -> pd.DataFrame:
    parts = []
    for state in states:
        state_dir = cross_qtr_dir / state.lower()
        if not state_dir.exists():
            print(f"  WARNING: {state_dir} not found -- skipping {state.upper()}")
            continue
        for train_dir in sorted(state_dir.iterdir()):
            m = TRAIN_DIR_RE.match(train_dir.name)
            if not m:
                continue
            train_q, train_year = int(m.group(1)), int(m.group(2))
            for f in sorted(train_dir.glob("*.csv")):
                fm = FNAME_RE.search(f.stem)
                if fm is None:
                    continue
                if int(fm.group("year")) == train_year and int(fm.group("quarter")) == train_q:
                    df = pd.read_csv(f)
                    part = pd.DataFrame({
                        "GEOID":   df["name"].apply(lambda p: normalize_geoid(Path(p).stem)),
                        "pred":    pd.to_numeric(df["pred"],  errors="coerce"),
                        "label":   pd.to_numeric(df["label"], errors="coerce"),
                        "state":   state.upper(),
                        "quarter": train_q,
                        "year":    train_year,
                    })
                    parts.append(part.dropna(subset=["GEOID", "pred"]))
    if not parts:
        raise SystemExit(f"No diagonal prediction CSVs found under {cross_qtr_dir}.")
    total = pd.concat(parts, ignore_index=True)
    print(f"  Loaded {len(total):,} rows | {total['state'].nunique()} state(s) | "
          f"{total['GEOID'].nunique():,} unique tracts")
    return total


def compute_instability(diag: pd.DataFrame) -> pd.DataFrame:
    per_qtr = (
        diag.groupby(["state", "GEOID", "quarter"])["pred"]
        .mean()
        .reset_index(name="pred_mean")
    )
    instab = (
        per_qtr.groupby(["state", "GEOID"])
        .agg(
            seasonal_std   = ("pred_mean", "std"),
            seasonal_range = ("pred_mean", lambda x: x.max() - x.min()),
            n_quarters     = ("pred_mean", "count"),
        )
        .reset_index()
    )
    labels = diag.groupby(["state", "GEOID"])["label"].mean().reset_index(name="label")
    return instab.merge(labels, on=["state", "GEOID"], how="left").dropna(subset=["seasonal_std"])


def load_lc(lc_dir: Path, states: list) -> pd.DataFrame:
    parts = []
    for state in states:
        path = lc_dir / f"lc_{state.lower()}.csv"
        if not path.exists():
            print(f"  WARNING: {path} not found -- skipping {state.upper()}")
            continue
        df = pd.read_csv(path, dtype={0: str}, index_col=0)
        df.index.name = "GEOID"
        df = df.reset_index()
        df["GEOID"] = df["GEOID"].apply(normalize_geoid)
        raw_cols = [c for c in df.columns if c != "GEOID"]
        df = df.rename(columns={c: snake_case(c) for c in raw_cols})
        df["state"] = state.upper()
        parts.append(df)
    if not parts:
        raise SystemExit(f"No LC files found in {lc_dir}.")
    return pd.concat(parts, ignore_index=True)


def load_ruca(ruca_csv: Path) -> pd.DataFrame:
    ruca = pd.read_csv(ruca_csv, dtype={"geoid": str})
    ruca["GEOID"] = ruca["geoid"].apply(normalize_geoid)
    ruca["ruca"] = ruca["ruca_category_usda_ers_2010"].map(
        lambda x: x if x in ("Metropolitan", "Micropolitan") else "Rural/SmallTown"
    )
    return ruca[["GEOID", "ruca"]].drop_duplicates(subset="GEOID")


# ---------------------------------------------------------------------------
def run_correlations(merged: pd.DataFrame, lc_cols: list,
                     group_col: str = "state") -> pd.DataFrame:
    rows = []
    groups = list(merged.groupby(group_col)) + [("POOLED", merged)]
    for label, grp in groups:
        sub = grp.dropna(subset=["seasonal_std"])
        for cls in lc_cols:
            s = sub[[cls, "seasonal_std"]].dropna()
            if len(s) < 10 or s[cls].std() < 1e-9:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r, p = scipy_stats.pearsonr(s[cls], s["seasonal_std"])
            if np.isnan(r):
                continue
            rows.append({"group": label, "lc_class": cls, "r": round(r, 4),
                          "p": round(p, 6), "n": len(s)})
    return pd.DataFrame(rows)


def run_correlations_by_ruca(merged: pd.DataFrame, lc_cols: list) -> pd.DataFrame:
    rows = []
    for (state, ruca), grp in merged.groupby(["state", "ruca"]):
        sub = grp.dropna(subset=["seasonal_std"])
        if len(sub) < 15:
            continue
        for cls in lc_cols:
            s = sub[[cls, "seasonal_std"]].dropna()
            if len(s) < 10 or s[cls].std() < 1e-9:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r, p = scipy_stats.pearsonr(s[cls], s["seasonal_std"])
            if np.isnan(r):
                continue
            rows.append({"state": state, "ruca": ruca, "lc_class": cls,
                          "r": round(r, 4), "p": round(p, 6), "n": len(s)})
    return pd.DataFrame(rows)


def pick_reference(lc_cols: list, df: pd.DataFrame) -> str:
    """Largest-mean LC class — most common landscape type — used as OLS reference."""
    return df[lc_cols].mean().idxmax()


def run_ols(merged: pd.DataFrame, lc_cols: list, label: str,
            subset_mask=None) -> list:
    """OLS per state: seasonal_std ~ all sufficiently-variable LC classes − reference.

    Classes with mean < MIN_OLS_MEAN or std < MIN_OLS_STD are excluded to
    avoid near-zero regressors producing unstable (huge) coefficients."""
    rows = []
    data = merged if subset_mask is None else merged[subset_mask]
    for state, grp in data.groupby("state"):
        present = [
            c for c in lc_cols
            if c in grp.columns
            and grp[c].mean() > MIN_OLS_MEAN
            and grp[c].std()  > MIN_OLS_STD
        ]
        if len(present) < 2:
            continue
        ref = pick_reference(present, grp)
        terms = [c for c in present if c != ref]
        sub = grp.dropna(subset=["seasonal_std"] + present)
        if len(sub) < 20:
            continue
        formula = f"seasonal_std ~ {' + '.join(terms)}"
        try:
            m = smf.ols(formula, data=sub).fit()
        except Exception as e:
            print(f"  OLS failed for {state} ({label}): {e}")
            continue
        y_std = sub["seasonal_std"].std()
        for term in terms:
            coef = m.params.get(term)
            se   = m.bse.get(term)
            pval = m.pvalues.get(term)
            if coef is None:
                continue
            std_b = coef * sub[term].std() / y_std if y_std > 0 else np.nan
            rows.append({
                "sample": label, "state": state, "reference_class": ref,
                "term": term, "coef": round(coef, 6), "se": round(se, 6),
                "p": round(pval, 6), "standardized": round(std_b, 4),
                "r2": round(m.rsquared, 4), "n": len(sub),
            })
    return rows


# ---------------------------------------------------------------------------
def print_corr_table(corr_df: pd.DataFrame):
    print(f"\n{'group':<12} {'lc_class':<35} {'r':>8} {'p':>10} {'n':>7}")
    print("-" * 77)
    for _, row in corr_df.iterrows():
        sig = "*" if row["p"] < 0.05 else " "
        print(f"{row['group']:<12} {row['lc_class']:<35} {row['r']:>8.4f} "
              f"{row['p']:>10.5f}{sig} {row['n']:>7,}")


def print_ruca_corr_table(ruca_corr: pd.DataFrame):
    print(f"\n[Pearson r by RUCA category]")
    print(f"{'state':<6} {'ruca':<18} {'lc_class':<30} {'r':>8} {'p':>10} {'n':>6}")
    print("-" * 80)
    for _, row in ruca_corr.iterrows():
        sig = "*" if row["p"] < 0.05 else " "
        print(f"{row['state']:<6} {row['ruca']:<18} {row['lc_class']:<30} "
              f"{row['r']:>8.4f} {row['p']:>10.5f}{sig} {row['n']:>6,}")


# ---------------------------------------------------------------------------
def plot_corr_heatmap(corr_df: pd.DataFrame, out_dir: Path):
    """Heatmap: Pearson r for all LC classes × states + POOLED."""
    state_groups = [g for g in corr_df["group"].unique() if g != "POOLED"]
    pivot = corr_df[corr_df["group"] != "POOLED"].pivot_table(
        index="lc_class", columns="group", values="r", aggfunc="mean"
    )
    pooled_r = corr_df[corr_df["group"] == "POOLED"].set_index("lc_class")["r"]
    pivot["POOLED"] = pooled_r

    # Sort rows by mean |r| across states (most informative at top)
    pivot["_sort"] = pivot[state_groups].abs().mean(axis=1)
    pivot = pivot.sort_values("_sort", ascending=False).drop(columns=["_sort"])

    fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns) * 1.8),
                                     max(4, len(pivot) * 0.65)))
    vmax = 0.4
    im = ax.imshow(pivot.values.astype(float), cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=11)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([c.replace("_", " ").title() for c in pivot.index], fontsize=10)

    # Annotate cells
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(float(val)):
                v = float(val)
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                        fontsize=8.5, color="white" if abs(v) > 0.25 else "black",
                        fontweight="bold" if abs(v) > 0.15 else "normal")

    ax.axvline(len(pivot.columns) - 1.5, color="white", linewidth=2)  # separate POOLED
    plt.colorbar(im, ax=ax, label="Pearson r", shrink=0.8)
    ax.set_title("Pearson r: LC class vs seasonal prediction instability\n"
                 "(sorted by mean |r| across states; POOLED in rightmost column)",
                 fontsize=12)
    fig.tight_layout()
    out_path = out_dir / "instability_lc_corr_heatmap.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_all_lc_scatter(merged: pd.DataFrame, lc_cols: list, out_dir: Path):
    """One figure per state: grid of scatter plots for every LC class."""
    for state in sorted(merged["state"].unique()):
        grp = merged[merged["state"] == state].dropna(subset=["seasonal_std"])
        present = [c for c in lc_cols
                   if c in grp.columns and grp[c].notna().any() and grp[c].std() > 1e-6]
        if not present:
            continue
        ncols = 4
        nrows = int(np.ceil(len(present) / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(4 * ncols, 3.2 * nrows),
                                  squeeze=False)
        for i, cls in enumerate(present):
            ax = axes[i // ncols][i % ncols]
            sub = grp[[cls, "seasonal_std"]].dropna()
            if len(sub) < 5:
                ax.set_visible(False)
                continue
            ax.scatter(sub[cls], sub["seasonal_std"], s=5, alpha=0.35, color="#2171b5")
            slope, intercept, r, _, _ = scipy_stats.linregress(sub[cls], sub["seasonal_std"])
            xr = np.linspace(sub[cls].min(), sub[cls].max(), 100)
            ax.plot(xr, intercept + slope * xr, color="#e6550d", linewidth=1.8)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p_val = scipy_stats.pearsonr(sub[cls], sub["seasonal_std"])[1]
            sig = "*" if p_val < 0.05 else ""
            ax.set_title(f"{cls.replace('_', ' ').title()}\nr={r:+.3f}{sig}  (n={len(sub)})",
                          fontsize=9)
            ax.set_xlabel("LC fraction", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.25)
        # Shared y-label on first column
        for row_i in range(nrows):
            axes[row_i][0].set_ylabel("Seasonal instability (SD)", fontsize=8)
        # Hide unused panels
        for j in range(len(present), nrows * ncols):
            axes[j // ncols][j % ncols].set_visible(False)
        fig.suptitle(f"{STATE_LABELS.get(state.lower(), state)}: "
                     f"all LC fractions vs seasonal instability", fontsize=12)
        fig.tight_layout()
        out_path = out_dir / f"instability_lc_scatter_{state.lower()}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out_path}")


def plot_dominant_class(merged: pd.DataFrame, lc_cols: list, out_dir: Path):
    """Boxplot: seasonal instability grouped by which LC class dominates each tract."""
    df = merged.copy()
    present = [c for c in lc_cols if c in df.columns]
    df["dominant_lc"] = df[present].idxmax(axis=1)

    states = sorted(df["state"].unique())
    fig, axes = plt.subplots(1, len(states), figsize=(5 * len(states), 5), sharey=True)
    if len(states) == 1:
        axes = [axes]

    for ax, state in zip(axes, states):
        grp = df[df["state"] == state].dropna(subset=["seasonal_std"])
        counts = grp["dominant_lc"].value_counts()
        valid  = counts[counts >= MIN_DOM_N].index.tolist()
        # Sort by mean instability descending
        order = (
            grp[grp["dominant_lc"].isin(valid)]
            .groupby("dominant_lc")["seasonal_std"].mean()
            .sort_values(ascending=False).index.tolist()
        )
        if not order:
            ax.set_visible(False)
            continue
        data   = [grp[grp["dominant_lc"] == cls]["seasonal_std"].values for cls in order]
        colors = plt.cm.tab10(np.linspace(0, 0.9, len(order)))
        bp = ax.boxplot(data, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 1.8},
                        flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.4})
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
        tick_labels = [
            f"{cls.replace('_',' ').title()}\n(n={counts.get(cls,0)})" for cls in order
        ]
        ax.set_xticklabels(tick_labels, fontsize=8, rotation=25, ha="right")
        ax.set_title(STATE_LABELS.get(state.lower(), state), fontsize=12)
        ax.grid(True, alpha=0.3, axis="y")
    axes[0].set_ylabel("Seasonal instability (SD of quarter-mean predictions)")
    fig.suptitle("Seasonal instability by dominant land cover class\n"
                 f"(dominant = class with highest fraction; min n={MIN_DOM_N})",
                 fontsize=12)
    fig.tight_layout()
    out_path = out_dir / "instability_by_dominant_lc.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states",        nargs="+", default=STATES)
    p.add_argument("--cross-qtr-dir", type=Path, default=CROSS_QTR_DIR)
    p.add_argument("--lc-dir",        type=Path, default=LC_DIR)
    p.add_argument("--ruca-csv",      type=Path, default=RUCA_CSV)
    p.add_argument("--out-dir",       type=Path, default=OUT_DIR)
    args = p.parse_args()

    print("Loading within-season diagonal predictions...")
    diag   = load_diagonal_preds(args.cross_qtr_dir, args.states)
    instab = compute_instability(diag)
    print(f"  {len(instab):,} tracts with seasonal_std")

    print("\nLoading land cover and RUCA...")
    lc   = load_lc(args.lc_dir, args.states)
    ruca = load_ruca(args.ruca_csv)
    lc_cols_all = [c for c in lc.columns if c not in ("GEOID", "state")]

    merged = (
        instab
        .merge(lc.drop(columns=["state"]), on="GEOID", how="inner")
        .merge(ruca, on="GEOID", how="left")
    )
    lc_cols = [c for c in lc_cols_all if c in merged.columns and merged[c].notna().any()]
    print(f"  Merged: {len(merged):,} tracts, {len(lc_cols)} LC classes")

    print("\n[Pearson r: all LC classes vs seasonal instability, per state + pooled]")
    corr_df = run_correlations(merged, lc_cols, group_col="state")
    print_corr_table(corr_df)

    ruca_corr = run_correlations_by_ruca(merged, lc_cols)
    print_ruca_corr_table(ruca_corr)

    print("\n[OLS: seasonal_std ~ LC fractions (full sample, per state)]")
    ols_rows  = run_ols(merged, lc_cols, label="full")
    print("\n[OLS: seasonal_std ~ LC fractions (Metropolitan only — RUCA control)]")
    metro_mask = merged["ruca"] == "Metropolitan"
    ols_rows  += run_ols(merged, lc_cols, label="metro_only", subset_mask=metro_mask)

    ols_df = pd.DataFrame(ols_rows)
    if not ols_df.empty:
        print(f"\n{'sample':<12} {'state':<6} {'ref':<20} {'term':<28} "
              f"{'coef':>10} {'p':>10} {'std_b':>8} {'r2':>6} {'n':>6}")
        print("-" * 102)
        for _, row in ols_df.iterrows():
            sig = "*" if row["p"] < 0.05 else " "
            print(f"{row['sample']:<12} {row['state']:<6} {row['reference_class']:<20} "
                  f"{row['term']:<28} {row['coef']:>10.5f} {row['p']:>10.5f}{sig} "
                  f"{row['standardized']:>8.4f} {row['r2']:>6.4f} {row['n']:>6}")
        print("\n  (std_b = coef × SD(x)/SD(y); reference class omitted per regression)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corr_df.to_csv(args.out_dir / "instability_lc_corr.csv",         index=False)
    ruca_corr.to_csv(args.out_dir / "instability_lc_corr_by_ruca.csv", index=False)
    if not ols_df.empty:
        ols_df.to_csv(args.out_dir / "instability_lc_ols.csv", index=False)
    print(f"\nWrote instability_lc_corr.csv, instability_lc_corr_by_ruca.csv"
          + (", instability_lc_ols.csv" if not ols_df.empty else ""))

    plot_corr_heatmap(corr_df, args.out_dir)
    plot_all_lc_scatter(merged, lc_cols, args.out_dir)
    plot_dominant_class(merged, lc_cols, args.out_dir)


if __name__ == "__main__":
    main()
