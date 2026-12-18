"""
Renames existing experiment directories from the OLD, undifferentiated
naming (<state>_q<quarter>_<year>_<variable>_<model-name>_v<N>) to the
NEW, disambiguated naming (..._<model-name>_<param-value>_v<N>, e.g.
ssl4eo_vit's ssl_method) -- see generate_train_config.py's
exp_base_suffix()/BACKBONE_DISAMBIGUATING_PARAMS for why this distinction
now matters: training a second variant (e.g. moco, once dino already
exists) for the same state/quarter/year/variable would otherwise land at
the undifferentiated name's next v<N>, indistinguishable from the first
by name alone.

Only renames the DIRECTORY itself -- checkpoints (model_epoch*.torch),
preds CSVs, test_indices.txt, and any cross_quarter/ or cross_state/
subfolder inside don't encode model-name/variant in their own filenames
(confirmed from sail's engine.py: a preds CSV's name is built from
dataset.prefix, the IMAGERY identity, not experiment_name), so a plain
directory rename carries everything inside along correctly with nothing
else to touch.

Dry-run by default -- prints every rename it WOULD do, renames nothing.
Pass --execute once the printed list looks right.

Usage:
    python pipeline_configs/rename_backbone_variant_dirs.py \
        --state oh --variable wealth_index --model-name ssl4eo_vit \
        --model-param ssl_method=dino --years 2017 --quarters 1 2 3 4

    # once the printed list looks right:
    python pipeline_configs/rename_backbone_variant_dirs.py \
        --state oh --variable wealth_index --model-name ssl4eo_vit \
        --model-param ssl_method=dino --years 2017 --quarters 1 2 3 4 --execute
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_train_config import (  # noqa: E402
    exp_base_suffix, load_registry, parse_model_params, resolve_state_settings,
)


def find_renames(state, variable, model_name, model_params, years, quarters, registry):
    """Yields (year, quarter, old_dir, new_dir) for every directory that
    exists under the OLD undifferentiated naming and would move under the
    new disambiguated one. Pure planning -- renames nothing itself."""
    old_suffix = f"_{model_name}"
    new_suffix = exp_base_suffix(model_name, model_params)

    for year in years:
        for quarter in quarters:
            st = resolve_state_settings(state, registry)
            data_root = st["data_root_template"].format(state=state, year=year, quarter=quarter)
            data_root = data_root if data_root.endswith("/") else data_root + "/"
            output_dir = Path(data_root) / "artifacts"

            if not output_dir.is_dir():
                print(f"[Q{quarter} {year}] {output_dir} doesn't exist, skipping")
                continue

            old_exp_base = f"{state}_q{quarter}_{year}_{variable}{old_suffix}"
            new_exp_base = f"{state}_q{quarter}_{year}_{variable}{new_suffix}"

            found_any = False
            for old_dir in sorted(output_dir.glob(f"{old_exp_base}_v*")):
                # Belt-and-suspenders beyond the glob itself (which already
                # can't match a longer, already-disambiguated name like
                # ..._dino_v1 -- the literal "_v" right after model_name
                # wouldn't be there): only touch names of the exact shape
                # <old_exp_base>_v<digits>, nothing else.
                rest = old_dir.name[len(old_exp_base):]
                if not (rest.startswith("_v") and rest[2:].isdigit()):
                    continue
                found_any = True
                version = rest[1:]  # "v1"
                new_dir = output_dir / f"{new_exp_base}_{version}"
                yield year, quarter, old_dir, new_dir

            if not found_any:
                print(f"[Q{quarter} {year}] no directory matching {old_exp_base}_v<N> under {output_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", required=True)
    p.add_argument("--variable", required=True)
    p.add_argument("--model-name", required=True, help="e.g. ssl4eo_vit")
    p.add_argument("--model-param", nargs="+", required=True, metavar="KEY=VALUE",
                    help="The disambiguating param(s) these runs were actually trained with, "
                         "e.g. ssl_method=dino -- becomes the new suffix.")
    p.add_argument("--years", nargs="+", type=int, required=True)
    p.add_argument("--quarters", nargs="+", type=int, required=True, choices=[1, 2, 3, 4])
    p.add_argument("--execute", action="store_true",
                    help="Actually rename (default: dry-run, print what would happen and exit)")
    args = p.parse_args()

    state = args.state.lower()
    model_params = parse_model_params(args.model_param)
    new_suffix = exp_base_suffix(args.model_name, model_params)
    if new_suffix == f"_{args.model_name}":
        raise SystemExit(
            f"--model-param {args.model_param} didn't change anything (suffix is still "
            f"{new_suffix!r}) -- check generate_train_config.py's BACKBONE_DISAMBIGUATING_PARAMS "
            f"has an entry for --model-name {args.model_name!r}, and that you passed that key."
        )

    registry = load_registry()
    renames = list(find_renames(state, args.variable, args.model_name, model_params,
                                 args.years, args.quarters, registry))

    for year, quarter, old_dir, new_dir in renames:
        if new_dir.exists():
            print(f"[Q{quarter} {year}] SKIPPING {old_dir.name} -> {new_dir.name} (target already exists)")
            continue
        print(f"[Q{quarter} {year}] {old_dir.name}  ->  {new_dir.name}")
        if args.execute:
            old_dir.rename(new_dir)

    if not args.execute:
        print(f"\nDry run only -- {len(renames)} directory(ies) would be renamed, nothing touched. "
              f"Re-run with --execute once this list looks right.")
    else:
        print(f"\nRenamed {len(renames)} directory(ies).")


if __name__ == "__main__":
    main()
