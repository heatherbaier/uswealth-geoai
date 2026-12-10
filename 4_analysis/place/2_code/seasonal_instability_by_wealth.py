"""
Analysis 12a: Seasonal instability of wealth predictions across the full wealth spectrum.

Seasonal instability = per-tract SD of predictions across Q1–Q4 within-season
diagonal runs, where each quarter's value is first averaged over 2016–2019 to
isolate season-to-season variance from year-to-year noise.

Covers the full wealth spectrum (poorest Q1 → richest Q5):
  1. Mean seasonal_std by quintile, per state + pooled (table).
  2. Pearson and Spearman r(wealth label, seasonal_std), per state + pooled.
  3. Kruskal-Wallis H test: does instability differ across quintiles?
  4. Per-quarter mean prediction by quintile — which season is least stable
     for which wealth group, and in which direction (over/under-prediction)?
  5. Seasonal bias table: mean(pred − label) by quintile × quarter, showing
     where the model systematically over- or under-predicts.

Outputs:
  instability_by_tract.csv           per-tract seasonal_std, label, wealth_quintile
  instability_by_quintile.csv        mean/median seasonal_std by state × quintile
  seasonal_bias_by_quintile.csv      mean bias by state × quintile × quarter
  instability_by_quintile_boxplot.png  distribution of instability per quintile
  instability_by_quintile_line.png     mean instability across Q1→Q5 per state
  seasonal_profile_by_quintile.png     per-quarter mean pred vs true label by quintile

Usage:
    python Individual_States/12_lc_analysis/seasonal_instability_by_wealth.py
    python Individual_States/12_lc_analysis/seasonal_instability_by_wealth.py --states oh pa
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# ---------------------------------------------------------------------------
SCRIPT_DIR    = Path(__file__).resolve().parent
REPO_ROOT     = SCRIPT_DIR.parents[1]
CROSS_QTR_DIR = REPO_ROOT / "uswealth-geoai" / "out_cross_quarter" / "cross_quarter_csvs"
OUT_DIR       = SCRIPT_DIR

STATES        = ["az", "ca", "oh", "pa"]
STATE_LABELS  = {"az": "Arizona", "ca": "California", "oh": "Ohio", "pa": "Pennsylvania"}
N_QUINTILES   = 5
STATE_COLORS  = {"AZ": "#e6550d", "CA": "#756bb1", "OH": "#2c7bb6", "PA": "#1a9641"}
QTR_LABELS    = {1: "Q1\n(Win)", 2: "Q2\n(Spr)", 3: "Q3\n(Sum)", 4: "Q4\n(Fall)"}

TRAIN_DIR_RE  = re.compile(r"^q(\d)_(\d{4})$")
FNAME_RE      = re.compile(
    r"epoch\d+_valset_(?P<state>[a-z]+)_(?P<year>\d{4})_q(?P<quarter>[1-4])_s2",
    re.IGNORECASE,
)


def normalize_geoid(x) -> str:
    return str(x).strip().lstrip("0").zfill(11)


# ---------------------------------------------------------------------------
def load_diagonal_preds(cross_qtr_dir: Path, states: list) -> pd.DataFrame:
    """Load all within-season diagonal CSVs (train_q == test_q, train_year == test_year)."""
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
    """Per-tract seasonal_std = SD of quarter-mean predictions (years averaged first)."""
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
            mean_pred      = ("pred_mean", "mean"),
        )
        .reset_index()
    )
    labels = diag.groupby(["state", "GEOID"])["label"].mean().reset_index(name="label")
    return instab.merge(labels, on=["state", "GEOID"], how="left")


def assign_quintiles(instab: pd.DataFrame) -> pd.DataFrame:
    """State-level wealth quintiles from label distribution (consistent with Analysis 11)."""
    parts = []
    for state, grp in instab.groupby("state"):
        grp = grp.copy()
        try:
            grp["wealth_quintile"] = pd.qcut(
                grp["label"], q=N_QUINTILES,
                labels=range(1, N_QUINTILES + 1), duplicates="drop"
            ).astype("Int64")
        except ValueError:
            grp["wealth_quintile"] = pd.NA
        parts.append(grp)
    return pd.concat(parts, ignore_index=True)


def compute_seasonal_profile(diag: pd.DataFrame, instab: pd.DataFrame) -> pd.DataFrame:
    """Per-state × quintile × quarter: mean prediction, mean true label, and bias.

    Merges the per-row predictions (all years) with the quintile assignment
    so we can see how the model's prediction for each wealth group changes
    across seasons, and in which direction the bias runs."""
    q_map = instab.dropna(subset=["wealth_quintile"])[["state", "GEOID", "wealth_quintile"]]
    d = diag.merge(q_map, on=["state", "GEOID"], how="inner")
    profile = (
        d.groupby(["state", "wealth_quintile", "quarter"])
        .agg(
            mean_pred  = ("pred",  "mean"),
            mean_label = ("label", "mean"),
            n_obs      = ("pred",  "count"),
            n_tracts   = ("GEOID", "nunique"),
        )
        .reset_index()
    )
    profile["bias"] = profile["mean_pred"] - profile["mean_label"]
    return profile


# ---------------------------------------------------------------------------
def report_by_quintile(instab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for state, grp in list(instab.groupby("state")) + [("POOLED", instab)]:
        for q, qgrp in grp.dropna(subset=["wealth_quintile"]).groupby("wealth_quintile"):
            rows.append({
                "state": state, "wealth_quintile": int(q), "n": len(qgrp),
                "mean_seasonal_std":   round(qgrp["seasonal_std"].mean(),   5),
                "median_seasonal_std": round(qgrp["seasonal_std"].median(), 5),
                "sd_seasonal_std":     round(qgrp["seasonal_std"].std(),    5),
                "mean_label":          round(qgrp["label"].mean(),           4),
            })
    return pd.DataFrame(rows)


def run_correlations(instab: pd.DataFrame):
    print(f"\n{'state':<10} {'r_pearson':>12} {'r_spearman':>12} {'p_pearson':>12} {'n':>7}")
    print("-" * 58)
    for label, sub in list(instab.groupby("state")) + [("POOLED", instab)]:
        sub = sub.dropna(subset=["seasonal_std", "label"])
        if len(sub) < 10:
            continue
        r_p, p_p = scipy_stats.pearsonr(sub["label"], sub["seasonal_std"])
        r_s, _   = scipy_stats.spearmanr(sub["label"], sub["seasonal_std"])
        sig = "*" if p_p < 0.05 else " "
        print(f"{label:<10} {r_p:>12.4f} {r_s:>12.4f} {p_p:>11.5f}{sig} {len(sub):>7,}")


def run_kruskal(instab: pd.DataFrame):
    print("\n[Kruskal-Wallis: seasonal_std across wealth quintiles]")
    for label, grp in list(instab.groupby("state")) + [("POOLED", instab)]:
        groups = [
            g["seasonal_std"].dropna().values
            for _, g in grp.dropna(subset=["wealth_quintile"]).groupby("wealth_quintile")
            if len(g) >= 5
        ]
        if len(groups) < 2:
            continue
        h, p = scipy_stats.kruskal(*groups)
        sig = "*" if p < 0.05 else " "
        print(f"  {label:<10} H={h:.3f}  p={p:.5f}{sig}")


def print_seasonal_bias(profile: pd.DataFrame):
    """Print mean bias (pred − label) by quintile × quarter to show directional errors."""
    print("\n[Seasonal bias (mean pred − label) by quintile × quarter]")
    for state, grp in list(profile.groupby("state")) + [("POOLED", profile)]:
        pivot = grp.pivot_table(index="wealth_quintile", columns="quarter",
                                values="bias", aggfunc="mean")
        print(f"\n  {state}  (+ = model over-predicts wealth, − = under-predicts)")
        header = f"  {'Quintile':<12}" + "".join(f"  {QTR_LABELS[q].replace(chr(10),' '):>12}" for q in [1,2,3,4])
        print(header)
        print("  " + "-" * (12 + 14 * 4))
        for q in range(1, N_QUINTILES + 1):
            if q not in pivot.index:
                continue
            row_str = f"  Q{q} ({'poorest' if q==1 else 'richest' if q==5 else '':>7})"
            for qtr in [1, 2, 3, 4]:
                val = pivot.loc[q, qtr] if qtr in pivot.columns else np.nan
                row_str += f"  {val:>+12.4f}" if not np.isnan(val) else f"  {'—':>12}"
            print(row_str)


# ---------------------------------------------------------------------------
def plot_boxplot(instab: pd.DataFrame, out_dir: Path):
    states = sorted(instab["state"].unique())
    fig, axes = plt.subplots(1, len(states), figsize=(4.5 * len(states), 5), sharey=True)
    if len(states) == 1:
        axes = [axes]
    colors = plt.cm.RdYlGn(np.linspace(0.15, 0.85, N_QUINTILES))
    for ax, state in zip(axes, states):
        grp = instab[instab["state"] == state].dropna(subset=["wealth_quintile", "seasonal_std"])
        data = [grp[grp["wealth_quintile"] == q]["seasonal_std"].values
                for q in range(1, N_QUINTILES + 1)]
        bp = ax.boxplot(data, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 1.8},
                        flierprops={"marker": ".", "markersize": 2, "alpha": 0.4})
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
        for i, d in enumerate(data):
            ax.text(i + 1, ax.get_ylim()[0], f"n={len(d)}",
                    ha="center", va="bottom", fontsize=7, color="#555")
        ax.set_title(STATE_LABELS.get(state.lower(), state), fontsize=12)
        ax.set_xlabel("Wealth quintile (1=poorest, 5=richest)")
        ax.set_xticks(range(1, N_QUINTILES + 1))
        ax.set_xticklabels([f"Q{q}" for q in range(1, N_QUINTILES + 1)])
        ax.grid(True, alpha=0.3, axis="y")
    axes[0].set_ylabel("Seasonal instability (SD of quarter-mean predictions)")
    fig.suptitle("Distribution of seasonal instability by wealth quintile", fontsize=13)
    fig.tight_layout()
    out_path = out_dir / "instability_by_quintile_boxplot.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_instability_line(instab: pd.DataFrame, out_dir: Path):
    """Line plot: mean seasonal_std per quintile (1→5), one line per state + pooled.

    Shows the full wealth-spectrum trend clearly, with ±1 SE shading."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for state, grp in instab.groupby("state"):
        q_stats = (
            grp.dropna(subset=["wealth_quintile", "seasonal_std"])
            .groupby("wealth_quintile")["seasonal_std"]
            .agg(mean="mean", se=lambda x: x.std() / np.sqrt(len(x)))
            .reset_index()
        )
        q_stats["wealth_quintile"] = q_stats["wealth_quintile"].astype(int)
        color = STATE_COLORS.get(state)
        ax.plot(q_stats["wealth_quintile"], q_stats["mean"], marker="o",
                label=STATE_LABELS.get(state.lower(), state), color=color, linewidth=2)
        ax.fill_between(q_stats["wealth_quintile"],
                        q_stats["mean"] - q_stats["se"],
                        q_stats["mean"] + q_stats["se"],
                        alpha=0.15, color=color)

    pooled = (
        instab.dropna(subset=["wealth_quintile", "seasonal_std"])
        .groupby("wealth_quintile")["seasonal_std"]
        .agg(mean="mean", se=lambda x: x.std() / np.sqrt(len(x)))
        .reset_index()
    )
    pooled["wealth_quintile"] = pooled["wealth_quintile"].astype(int)
    ax.plot(pooled["wealth_quintile"], pooled["mean"], marker="s", label="Pooled",
            color="black", linewidth=2.5, linestyle="--")

    ax.set_xlabel("Wealth quintile (1=poorest, 5=richest)", fontsize=12)
    ax.set_ylabel("Mean seasonal instability (SD of quarter predictions)", fontsize=11)
    ax.set_title("Seasonal instability across the full wealth spectrum\n(±1 SE shading per state)",
                  fontsize=12)
    ax.set_xticks(range(1, N_QUINTILES + 1))
    ax.set_xticklabels([f"Q{q}\n({'poorest' if q==1 else 'richest' if q==5 else ''})"
                        for q in range(1, N_QUINTILES + 1)])
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = out_dir / "instability_by_quintile_line.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_seasonal_profile(profile: pd.DataFrame, out_dir: Path):
    """Line plot: for each wealth quintile, mean model prediction per season.

    Solid lines = model predictions per quarter; dashed = true label mean.
    Directly shows which season causes over/under-prediction for each wealth group."""
    states = sorted(profile["state"].unique())
    fig, axes = plt.subplots(1, len(states), figsize=(5.5 * len(states), 5), sharey=False)
    if len(states) == 1:
        axes = [axes]
    q_colors = plt.cm.RdYlGn(np.linspace(0.1, 0.9, N_QUINTILES))
    q_labels_text = {1: "Q1 (poorest)", 2: "Q2", 3: "Q3 (middle)", 4: "Q4", 5: "Q5 (richest)"}

    for ax, state in zip(axes, states):
        grp = profile[profile["state"] == state]
        for q in range(1, N_QUINTILES + 1):
            qg = grp[grp["wealth_quintile"] == q].sort_values("quarter")
            if qg.empty or len(qg) < 2:
                continue
            color = q_colors[q - 1]
            ax.plot(qg["quarter"], qg["mean_pred"], marker="o", color=color,
                    label=q_labels_text[q], linewidth=2, zorder=3)
            # True label as dashed horizontal line (constant per quintile)
            mean_lbl = qg["mean_label"].mean()
            ax.axhline(mean_lbl, color=color, linestyle="--", alpha=0.6, linewidth=1, zorder=2)

        ax.set_title(STATE_LABELS.get(state.lower(), state), fontsize=12)
        ax.set_xlabel("Season")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels([QTR_LABELS[q] for q in [1, 2, 3, 4]])
        ax.axhline(0, color="grey", linewidth=0.8, linestyle=":", alpha=0.5)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Mean predicted wealth (solid) vs true label (dashed)")
    handles, labels_leg = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels_leg, title="Wealth quintile",
               loc="lower center", ncol=N_QUINTILES,
               bbox_to_anchor=(0.5, -0.08), fontsize=9)
    fig.suptitle(
        "Seasonal wealth prediction profile by quintile\n"
        "Solid = model prediction per season  |  Dashed = true label mean",
        fontsize=12,
    )
    fig.tight_layout()
    out_path = out_dir / "seasonal_profile_by_quintile.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_bias_heatmap(profile: pd.DataFrame, out_dir: Path):
    """Heatmap: mean bias (pred − label) for each quintile × quarter, per state."""
    states = sorted(profile["state"].unique())
    fig, axes = plt.subplots(1, len(states), figsize=(3.5 * len(states), 4))
    if len(states) == 1:
        axes = [axes]
    for ax, state in zip(axes, states):
        grp = profile[profile["state"] == state]
        pivot = grp.pivot_table(index="wealth_quintile", columns="quarter",
                                values="bias", aggfunc="mean")
        pivot = pivot.reindex(index=range(1, N_QUINTILES + 1), columns=[1, 2, 3, 4])
        vmax = max(abs(pivot.values[~np.isnan(pivot.values)].max()), 0.01)
        im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Q1\nWin", "Q2\nSpr", "Q3\nSum", "Q4\nFal"], fontsize=9)
        ax.set_yticks(range(N_QUINTILES))
        ax.set_yticklabels([f"Q{q}{'▼' if q==1 else '▲' if q==5 else ''}"
                            for q in range(1, N_QUINTILES + 1)], fontsize=9)
        for i in range(N_QUINTILES):
            for j in range(4):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:+.3f}", ha="center", va="center",
                            fontsize=7.5, color="white" if abs(val) > vmax * 0.6 else "black")
        ax.set_title(STATE_LABELS.get(state.lower(), state), fontsize=11)
        plt.colorbar(im, ax=ax, shrink=0.8, label="Bias (pred−label)")
    axes[0].set_ylabel("Wealth quintile (1=poorest ▼, 5=richest ▲)", fontsize=10)
    fig.suptitle("Seasonal prediction bias by wealth quintile\n(+ = model over-predicts wealth)",
                  fontsize=12)
    fig.tight_layout()
    out_path = out_dir / "seasonal_bias_heatmap.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--states", nargs="+", default=STATES)
    p.add_argument("--cross-qtr-dir", type=Path, default=CROSS_QTR_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    print("Loading within-season diagonal predictions...")
    diag   = load_diagonal_preds(args.cross_qtr_dir, args.states)
    instab = compute_instability(diag)
    instab = assign_quintiles(instab)
    instab = instab.dropna(subset=["seasonal_std"])
    print(f"  {len(instab):,} tracts with seasonal_std")

    print("\n[Correlations: wealth label vs seasonal instability]")
    run_correlations(instab)
    run_kruskal(instab)

    summary = report_by_quintile(instab)
    print(f"\n[Mean seasonal_std by quintile (full wealth spectrum)]")
    print(summary.to_string(index=False))

    profile = compute_seasonal_profile(diag, instab)
    print_seasonal_bias(profile)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    instab.to_csv(args.out_dir / "instability_by_tract.csv",    index=False)
    summary.to_csv(args.out_dir / "instability_by_quintile.csv", index=False)
    profile.to_csv(args.out_dir / "seasonal_bias_by_quintile.csv", index=False)
    print(f"\nWrote instability_by_tract.csv, instability_by_quintile.csv, "
          f"seasonal_bias_by_quintile.csv")

    plot_boxplot(instab, args.out_dir)
    plot_instability_line(instab, args.out_dir)
    plot_seasonal_profile(profile, args.out_dir)
    plot_bias_heatmap(profile, args.out_dir)


if __name__ == "__main__":
    main()
