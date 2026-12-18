"""
Sanity-check a state's trained checkpoints: R^2, mean signed error (bias),
and error std dev per quarter, loaded straight from sail's `task: validate`
output (epoch<N>_valset_<dataset-prefix>_preds.csv /
epoch<N>_full_<dataset-prefix>_preds.csv -- see
sail/src/sail/engine.py::run_validation; the dataset-prefix segment was
added in sail PR #23, so a config generated/validated before that PR
produced the shorter epoch<N>_valset_preds.csv name instead -- re-run
task: validate once to pick up the new name if --preds-glob below finds
nothing for an older quarter).

Only ever finds ONE match per quarter directory: this glob is
non-recursive and looks directly under artifacts/<experiment>/, not
artifacts/<experiment>/cross_quarter/ -- cross-quarter generalization
runs (generate_cross_validate_config.py) deliberately write there instead
(sail PR #25's validator.output_subdir) specifically so they don't show
up here and break the "exactly 1 match = this model's own held-out test
set" assumption this script depends on.

Once more than one target variable has been trained for a state, each
quarter's artifacts/ has one experiment dir PER variable (exp_base =
f"{state}_q{quarter}_{year}_{variable}", same convention as
build_cross_quarter_r2_matrix.py/analyze_transfer_penalty_landcover.py),
so the default glob's `artifacts/*/` now matches all of them --
pass --variable to pick one (narrows the glob to that experiment dir
specifically) instead of silently trying to validate every variable's
preds at once.

Replaces the per-state validation_oh.ipynb / validation_az.ipynb notebooks
(which were the same ~35 cells copy-pasted with different hardcoded paths,
and a validation_az.ipynb left half-finished mid-copy) with one script
driven by --state / --imagery-root. Also fixes a bug those notebooks had:
their x-axis tick labels were a hardcoded 15-entry list assuming every
state has exactly q2_2016..q4_2019 trained -- wrong for any state with a
different quarter range or fewer quarters trained (which is every state
except OH right now). Ticks here are built from whatever quarters were
actually found.

Usage:
    python validate.py --state oh --imagery-root /data/hbaier/new_data/tlag/imagery

    # Multiple variables trained for this state -- pick one:
    python validate.py --state az --imagery-root /data/hbaier/new_data/tlag/az_imagery \
        --variable wealth_index_sat --out-dir ./out_validation/az_wealth_index_sat
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline_configs"))
from generate_train_config import exp_base_suffix, parse_model_params  # noqa: E402

# Experiment dir naming convention shared with build_cross_quarter_r2_matrix.py /
# analyze_transfer_penalty_landcover.py: artifacts/<state>_q<quarter>_<year>_<variable>_v<N>/
EXP_DIR_RE = re.compile(r"^.+_q\d_\d{4}_(?P<variable>.+)_v\d+$")


def discover_quarter_preds(imagery_root: Path, preds_glob: str, variable: "str | None",
                            model_name: "str | None" = None):
    quarters = []
    for qdir in sorted(imagery_root.glob("q[1-4]_????_s2*")):
        m = re.match(r"q([1-4])_(\d{4})_s2", qdir.name)
        if not m:
            continue
        quarter, year = int(m.group(1)), int(m.group(2))
        matches = sorted(qdir.glob(preds_glob))
        if len(matches) > 1 and not (variable and model_name):
            # artifacts/*/ matched more than one experiment dir -- could be
            # several variables trained here, several backbones (a non-
            # "swin" --model-name folds into this same segment of the dir
            # name, see generate_train_config.py's exp_base), or both.
            # List what's actually there instead of guessing or silently
            # mixing them together. EXP_DIR_RE can't cleanly separate
            # variable from model-name within this one captured group
            # (variable names themselves contain underscores), so this
            # shows the whole segment -- still enough to tell what's ambiguous.
            found = sorted({
                vm.group("variable") for p in matches
                if (vm := EXP_DIR_RE.match(p.parent.name))
            })
            hint = f" ({', '.join(found)})" if found else ""
            print(f"Skipping {qdir.name}: found {len(matches)} preds CSVs matching "
                  f"'{preds_glob}' -- multiple variables and/or backbones trained here{hint}; "
                  f"pass --variable and/or --model-name to pick one")
            continue
        if len(matches) != 1:
            print(f"Skipping {qdir.name}: found {len(matches)} preds CSVs "
                  f"matching '{preds_glob}' (expected exactly 1) -- run "
                  f"sail's task: validate for this quarter first")
            continue
        quarters.append({"year": year, "quarter": quarter, "preds_csv": matches[0]})
    quarters.sort(key=lambda q: (q["year"], q["quarter"]))
    return quarters


def validate_state(state, imagery_root, preds_glob, out_dir, variable=None, model_name=None):
    quarters = discover_quarter_preds(imagery_root, preds_glob, variable, model_name)
    if not quarters:
        raise SystemExit(f"No quarters found under {imagery_root} matching '{preds_glob}'")
    print(f"[{state}] Found {len(quarters)} validated quarters")

    rows = []
    for q in quarters:
        df = pd.read_csv(q["preds_csv"])
        r2 = r2_score(df["label"], df["pred"])
        bias = float(np.mean(df["pred"] - df["label"]))
        std = float(np.std(df["pred"] - df["label"]))
        n = len(df)
        label = f"q{q['quarter']}_{q['year']}"
        print(f"  {label}: r2={r2:.4f} bias={bias:+.4f} std={std:.4f} n={n} ({q['preds_csv']})")
        rows.append({"year": q["year"], "quarter": q["quarter"], "label": label,
                      "r2": r2, "bias": bias, "std": std, "n": n})

    summary = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"validation_summary_{state.lower()}.csv"
    summary.to_csv(summary_path, index=False)
    print(f"[{state}] Wrote {summary_path}")

    x = range(len(summary))
    for col, ylabel, fname in [
        ("r2", "R^2", "r2_by_quarter.png"),
        ("bias", "Mean signed error (pred - truth)", "bias_by_quarter.png"),
        ("std", "Std dev of signed error", "std_by_quarter.png"),
    ]:
        fig, ax = plt.subplots(figsize=(15, 8))
        if col == "bias":
            ax.axhline(0, color="black", lw=1, alpha=0.6)
        ax.plot(x, summary[col], "-o")
        ax.set_xticks(list(x))
        ax.set_xticklabels(summary["label"], rotation=45, ha="right")
        ax.set_ylabel(ylabel)
        model_tag = f" ({model_name})" if model_name else ""
        ax.set_title(f"{state.upper()}{model_tag}: {ylabel} by quarter")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=150)
        plt.close()
    print(f"[{state}] Wrote r2/bias/std plots to {out_dir}")

    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", required=True, help="State label, e.g. oh/az/ca/ga/pa (used for output naming/titles only)")
    p.add_argument("--imagery-root", required=True, type=Path,
                    help="geoetl tlag imagery root for this state, e.g. .../tlag/az_imagery")
    p.add_argument("--variable", default=None,
                    help="Target variable to validate, e.g. wealth_index/wealth_index_sat -- "
                         "required once more than one variable has been trained for this state "
                         "(each gets its own artifacts/<...>_<variable>_v<N>/ experiment dir, so "
                         "the default --preds-glob then matches more than one)")
    p.add_argument("--model-name", default=None,
                    help="Narrow to runs trained with this --model-name (e.g. satlas_swin, "
                         "ssl4eo_vit), matching generate_train_config.py's own exp_base suffix "
                         "convention (a non-'swin' backbone's experiment dir is "
                         "..._<variable>_<model-name>_v<N>). Needed once more than one backbone "
                         "has been trained for this state/variable, same reasoning as --variable "
                         "-- this script never builds a model itself, so there's no other way for "
                         "it to know which backbone's runs you mean.")
    p.add_argument("--model-param", nargs="+", default=None, metavar="KEY=VALUE",
                    help="Must match the --model-param each run was TRAINED with, e.g. "
                         "ssl_method=moco -- needed once --model-name covers several variants "
                         "(see generate_train_config.py's exp_base_suffix()/"
                         "BACKBONE_DISAMBIGUATING_PARAMS); without it, dino and moco runs for the "
                         "same state/quarter/year/variable are indistinguishable here too.")
    p.add_argument("--preds-glob", default=None,
                    help="Glob (relative to each q<n>_<year>_s2*/ dir) for the validate-task "
                         "output CSV. Default: artifacts/*/epoch*_valset_*_preds.csv, narrowed by "
                         "--variable and/or --model-name/--model-param when given")
    p.add_argument("--out-dir", type=Path, default=None,
                    help="Output dir (default: ./out_validation/<state>, narrowed with "
                         "_<variable> and/or _<model-name> when those are given)")
    args = p.parse_args()

    # Matches exp_base's real convention exactly: <state>_q<q>_<year>_<variable>
    # (_<model-name>[_<disambiguating param value>, e.g. ssl4eo_vit's
    # ssl_method] appended only for a non-"swin" backbone) -- see
    # generate_train_config.py's exp_base_suffix().
    model_params = parse_model_params(args.model_param)
    model_suffix = exp_base_suffix(args.model_name or "swin", model_params)  # '' or '_<model-name>[_<value>]'
    model_tag = model_suffix.lstrip("_") or None  # for display/gating, same role "model_name" played before
    name_suffix = (f"_{args.variable}" if args.variable else "") + model_suffix

    preds_glob = args.preds_glob
    if preds_glob is None:
        preds_glob = (f"artifacts/*{name_suffix}_v*/epoch*_valset_*_preds.csv"
                      if name_suffix else "artifacts/*/epoch*_valset_*_preds.csv")

    out_dir = args.out_dir or Path(f"./out_validation/{args.state.lower()}{name_suffix}")

    validate_state(args.state, args.imagery_root, preds_glob, out_dir,
                    variable=args.variable, model_name=model_tag)


if __name__ == "__main__":
    main()
