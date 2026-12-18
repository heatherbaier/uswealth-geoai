"""
Generate a ready-to-launch sail train config from --state/--year/--quarter/
--variable, and a matching SLURM job file that runs it via the installed
`simba` command -- no `cd` into the sail repo needed at any point, only
`pip install -r requirements.txt` (from this repo's root) once.

See generate_download_config.py's docstring for why this -- and
state_registry.yml -- live here in pipeline_configs/ rather than inside
sail's own repo.

Per-state settings that must stay IDENTICAL across every quarter/year/
variable for that state (spatial_block_deg, band_mean, band_std, the
data_root/prefix naming convention) come from state_registry.yml (kept
next to this script) -- fill that in once per state, using the real
output of sail's find_spatial_block_deg.py and compute_shared_band_stats.py
(not guesses), and every config generated for that state reuses those
exact values automatically.

experiment_name always encodes state+quarter+year+variable, so training
wealth_index_sat and wealth_index_housing_core for the same state/quarter
never collide and silently overwrite each other's checkpoints in the same
ckpt_dir. --version defaults to auto-detecting the next unused v<N> under
that state/quarter/variable's output_dir.

Generated configs are written under ./configs/sail/tlags/<state>/ in this
repo -- NOT tracked in git (see ../.gitignore's configs/sail/ entry,
matching sail's own configs/ being gitignored: any config here is fully
reconstructible from state_registry.yml + this script, no need to version
each run). Generated job files aren't tracked either.

Usage:
    python pipeline_configs/generate_train_config.py --state pa --year 2018 --quarter 1 \
        --variable wealth_index_sat
    # writes configs/sail/tlags/pa/pa_2018_q1_wealth_index_sat_train.yml AND
    # .sh, auto-picking the next unused version (v1, v2, ...)

    python pipeline_configs/generate_train_config.py --state pa --year 2018 --quarter 1 \
        --variable wealth_index_sat --launch
    # generates both files AND immediately runs `sbatch <job file>`
"""

import argparse
import os
import subprocess

import yaml

JOB_TEMPLATE = """#!/bin/bash
#SBATCH -N {nodes}            # number of nodes
#SBATCH -G {gpus}
#SBATCH -c {cpus}            # number of cores
#SBATCH -t {walltime}   # time in d-hh:mm:ss
#SBATCH -p {partition}      # partition
#SBATCH -q {qos}       # QOS
#SBATCH -J {experiment_name}
#SBATCH -o slurm.{experiment_name}.%j.out # file to save job's STDOUT (%j = JobId)
#SBATCH -e slurm.{experiment_name}.%j.err # file to save job's STDERR (%j = JobId)
#SBATCH --mail-type=ALL # Send an e-mail when a job starts, stops, or fails
#SBATCH --mail-user="%u@asu.edu"
#SBATCH --export=NONE   # Purge the job-submitting shell environment

#Load required software
module load mamba/latest

#Activate our environment
source activate {conda_env}

#Change to the directory of our project
cd {repo_dir}

#Run the installed simba command directly -- no cd into the sail repo
#needed, pip install -e ../sail (see ../requirements.txt) put it on PATH.
#Also writes output_dir/experiment_name/config_used.yaml (sail PR #21).
simba {config_path}
"""

TARGET_CHOICES = [
    "wealth_index",
    "wealth_index_sat",
    "wealth_index_housing_core",
    "wealth_index_transport",
    "wealth_index_financial",
    "wealth_index_utilities",
    "gas_heat_pct",
    "log_home_value",
    "single_family_pct",
    "rent_burdened_30plus_pct",
    "owner_burdened_30plus_pct",
    "solar_heat_pct"
]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state_registry.yml")

# sail model wrappers that re-scale sail's z-scored image batch into their
# own pretrained input convention at forward time, and so need this state's
# band_mean/band_std passed into model.params (not just dataset.*) to undo
# that z-score -- see e.g. sail's SatlasSwinRegressor/SSL4EOVitRegressor.
BACKBONES_NEEDING_BAND_STATS = {"satlas_swin", "ssl4eo_vit"}

# Some backbones cover several genuinely different pretrained checkpoints
# under the SAME --model-name (e.g. ssl4eo_vit's dino/moco/mae -- one sail
# wrapper class, selected via model.params.ssl_method, see
# sail/src/sail/models/ssl4eo_vit.py). Without this, two of those variants
# trained for the same state/quarter/year/variable would get the EXACT same
# exp_base and just land at the next free v<N> -- next_version()/
# latest_existing_version() have no way to tell them apart, so "the latest
# existing version" (every validate script's own default) would silently
# resolve to whichever variant was trained MOST RECENTLY, not whichever one
# you actually asked for. Mapped here (model_name -> ordered list of
# model_params keys) so every script that reconstructs or matches this
# naming convention stays in sync via exp_base_suffix() below, instead of
# six copies of this logic drifting apart.
BACKBONE_DISAMBIGUATING_PARAMS = {"ssl4eo_vit": ["ssl_method"]}


def exp_base_suffix(model_name: str, model_params: dict) -> str:
    """'' for the default "swin" backbone (every existing run's
    experiment_name/checkpoint path stays byte-identical to before
    --model-name existed); otherwise '_<model_name>' plus '_<value>' for
    each of that backbone's own BACKBONE_DISAMBIGUATING_PARAMS actually
    present in model_params, e.g. '_ssl4eo_vit_dino' vs '_ssl4eo_vit_moco'."""
    if model_name == "swin":
        return ""
    parts = [model_name]
    for key in BACKBONE_DISAMBIGUATING_PARAMS.get(model_name, []):
        if key in (model_params or {}):
            parts.append(str(model_params[key]))
    return "_" + "_".join(parts)


def load_registry(path=REGISTRY_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_state_settings(state, registry, registry_path=REGISTRY_PATH):
    if state not in registry:
        raise SystemExit(f"--state {state!r} not in {registry_path} "
                          f"(known states: {sorted(registry)})")
    st = registry[state]
    required = ["data_root_template", "base_prefix_template", "spatial_block_deg",
                "band_mean", "band_std", "in_channels"]
    missing = [k for k in required if st.get(k) is None]
    if missing:
        raise SystemExit(
            f"--state {state!r} is missing required settings in {registry_path}: "
            f"{missing}. Run find_spatial_block_deg.py / compute_shared_band_stats.py "
            f"(both in sail/scripts/) for {state} and fill these in before "
            f"generating train configs for it."
        )
    return st


def parse_model_params(entries) -> dict:
    """['ssl_method=moco', 'foo=bar'] -> {'ssl_method': 'moco', 'foo': 'bar'}.
    Values stay strings -- every current use (e.g. ssl_method) is a plain
    string; a backbone needing a non-string value should coerce it itself."""
    params = {}
    for entry in entries or []:
        if "=" not in entry:
            raise SystemExit(f"--model-param entry {entry!r} must be 'KEY=VALUE'")
        key, value = entry.split("=", 1)
        params[key] = value
    return params


def next_version(output_dir: str, exp_base: str) -> str:
    """Smallest v<N> not already present as a directory under output_dir."""
    n = 1
    while os.path.isdir(os.path.join(output_dir, f"{exp_base}_v{n}")):
        n += 1
    return f"v{n}"


def build_config(state, year, quarter, variable, epochs, lr, batch_size, version, registry,
                  model_name="swin", model_params=None):
    st = resolve_state_settings(state, registry)

    data_root = st["data_root_template"].format(state=state, year=year, quarter=quarter)
    base_prefix = st["base_prefix_template"].format(state=state, year=year, quarter=quarter)
    prefix = f"{base_prefix}_{variable}"

    data_root = data_root if data_root.endswith("/") else data_root + "/"
    output_dir = data_root + "artifacts/"

    # model_params must be settled BEFORE exp_base below -- a disambiguating
    # key like ssl4eo_vit's ssl_method has to already be in there for
    # exp_base_suffix() to fold it in (band_mean/band_std, auto-filled
    # next, never participate in exp_base -- only user-supplied params do).
    model_params = dict(model_params or {})
    if model_name in BACKBONES_NEEDING_BAND_STATS:
        # These backbones re-scale sail's z-scored image batch into their
        # own pretrained input convention at forward time (see e.g. sail's
        # SatlasSwinRegressor), which means undoing this state's own
        # z-score first -- they need the exact same band_mean/band_std
        # passed to the dataset above, not a copy that could drift.
        model_params.setdefault("band_mean", st["band_mean"])
        model_params.setdefault("band_std", st["band_std"])

    # Only non-default backbones get folded into exp_base -- keeps every
    # existing/default "swin" run's experiment_name and checkpoint path
    # byte-identical to before this option existed. A second backbone (or
    # a second variant of the SAME backbone, e.g. ssl4eo_vit's dino vs
    # moco -- see exp_base_suffix()/BACKBONE_DISAMBIGUATING_PARAMS above)
    # trained on the same state/quarter/year/variable needs its own name
    # here, same reasoning as variable already being in exp_base: two
    # different things trained on the same (state, quarter, year) must not
    # silently share one version-numbered output_dir.
    exp_base = f"{state}_q{quarter}_{year}_{variable}{exp_base_suffix(model_name, model_params)}"
    version = version or next_version(output_dir, exp_base)
    experiment_name = f"{exp_base}_{version}"

    cfg = {
        "task": "train",
        "experiment_name": experiment_name,
        "output_dir": output_dir,
        "dataset": {
            "type": "json",
            "data_root": data_root,
            "prefix": prefix,
            "batch_size": batch_size,
            "img_size": [256, 256],
            "num_workers": 0,
            "seed": 1337,
            "temporal": False,
            "write_files": True,
            "split": [0.8, 0.1, 0.1],
            "split_strategy": "stable",
            "spatial_block_deg": st["spatial_block_deg"],
            "band_mean": st["band_mean"],
            "band_std": st["band_std"],
        },
        "model": {
            "name": model_name,
            "params": {"in_channels": st["in_channels"], **model_params},
        },
        "trainer": {
            "epochs": epochs,
            "lr": lr,
            "device": "cuda",
            "eval_every": 1,
            "early_stop": None,
        },
    }
    return cfg, experiment_name


def write_job_file(job_path, experiment_name, config_path, nodes, gpus, cpus,
                    walltime, partition, qos, conda_env, repo_dir):
    content = JOB_TEMPLATE.format(
        nodes=nodes, gpus=gpus, cpus=cpus, walltime=walltime,
        partition=partition, qos=qos, experiment_name=experiment_name,
        conda_env=conda_env, repo_dir=repo_dir, config_path=config_path,
    )
    with open(job_path, "w") as f:
        f.write(content)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", required=True)
    p.add_argument("--year", required=True, type=int)
    p.add_argument("--quarter", required=True, type=int, choices=[1, 2, 3, 4])
    p.add_argument("--variable", required=True, choices=TARGET_CHOICES)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.00001)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--model-name", default="swin",
                    help="sail ModelRegistry name (default: swin, i.e. ImageNet Swin-V2-T, "
                         "unchanged from before this option existed). Other registered backbones, "
                         "e.g. satlas_swin, use this project's full 12-band stack by default too -- "
                         "band subsetting for a backbone pretrained on fewer/different bands is "
                         "handled inside that backbone's own sail model wrapper, not here.")
    p.add_argument("--model-param", nargs="+", default=None, metavar="KEY=VALUE",
                    help="Extra model.params entries for --model-name, e.g. --model-param "
                         "ssl_method=moco (see that backbone's own sail wrapper for which keys it "
                         "takes). band_mean/band_std are auto-filled for backbones that need them "
                         "(see BACKBONES_NEEDING_BAND_STATS) -- an explicit --model-param for one "
                         "of those keys overrides the auto-filled value, it doesn't duplicate it.")
    p.add_argument("--version", default=None,
                    help="Default: auto-detect the next unused v<N> for this "
                         "state/quarter/year/variable combo")
    p.add_argument("--out", default=None, help="Default: configs/sail/tlags/<state>/<state>_<year>_q<quarter>_<variable>_train.yml")
    p.add_argument("--job-out", default=None, help="Default: same path as --out, with .sh instead of .yml")
    p.add_argument("--no-job-file", action="store_true", help="Skip writing the SLURM job file")
    p.add_argument("--nodes", default="1")
    p.add_argument("--gpus", default="1")
    p.add_argument("--cpus", default="8")
    p.add_argument("--walltime", default="72:00:00")
    p.add_argument("--partition", default="general")
    p.add_argument("--qos", default="grp_hbaier")
    p.add_argument("--conda-env", default="geomain")
    p.add_argument("--repo-dir", default="/home/hbaier/packages/uswealth-geoai",
                    help="Working directory the SLURM job cd's into -- this project repo, "
                         "not sail (sail is used as an installed command, not by path)")
    p.add_argument("--launch", action="store_true",
                    help="Run `sbatch <job file>` immediately after writing it (requires the job file, i.e. not --no-job-file)")
    args = p.parse_args()

    registry = load_registry()
    model_params = parse_model_params(args.model_param)
    cfg, experiment_name = build_config(
        args.state, args.year, args.quarter, args.variable,
        args.epochs, args.lr, args.batch_size, args.version, registry,
        model_name=args.model_name, model_params=model_params,
    )

    out_path = args.out or os.path.join(
        PROJECT_ROOT, "configs", "sail", "tlags", args.state,
        f"{args.state}_{args.year}_q{args.quarter}_{args.variable}"
        f"{exp_base_suffix(args.model_name, model_params)}_train.yml"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Wrote {out_path}")
    print(f"experiment_name: {experiment_name}")

    job_path = None
    if not args.no_job_file:
        job_path = args.job_out or os.path.splitext(out_path)[0] + ".sh"
        write_job_file(job_path, experiment_name, out_path, args.nodes, args.gpus,
                        args.cpus, args.walltime, args.partition, args.qos,
                        args.conda_env, args.repo_dir)
        print(f"Wrote {job_path}")
        print(f"\n  sbatch {job_path}\n")
    else:
        print(f"\n  simba {out_path}\n")

    if args.launch:
        if job_path is None:
            raise SystemExit("--launch requires a job file -- drop --no-job-file")
        subprocess.run(["sbatch", job_path], check=True)


if __name__ == "__main__":
    main()
