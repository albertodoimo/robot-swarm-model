"""Check that the uv environment can run the sweep, without running a simulation.

* imports the third-party packages and the project modules the sweep uses
* builds optimization_config with Hydra (defaults, sweeper, interpolations)
* prints the grid size and the CPUs available to this process

Exits with status 1 if anything fails. Run from anywhere:
    .venv/bin/python scripts/mpcdf/check_env.py [extra Hydra overrides ...]

Extra overrides are the ones you would pass to the sweep, e.g.
agents.SPL_THRESHOLD_FOR_REPULSION=99, so the printed grid size matches the job.
"""

import importlib
import os
import platform
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO / "src/robot-swarm-model/core/config"
CONFIG_NAME = "optimization_config"

# same entries as run_simulation_for_optima.py; the code uses relative paths,
# so it has to run from the repository root
PROJECT_PATHS = [
    "./src/robot-swarm-model/",
    "./src/robot-swarm-model/core/",
    "./src/robot-swarm-model/plot/",
]

THIRD_PARTY = [
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "h5py",
    "tqdm",
    "hydra",
    "omegaconf",
    "optuna",
    "sqlalchemy",
    "joblib",
    "hydra_plugins.hydra_optuna_sweeper.optuna_sweeper",
    "hydra_plugins.hydra_joblib_launcher.joblib_launcher",
    "pynhhd",
    "gudhi",
    "ot",
    "shapely",
    "sklearn",
    "statsmodels",
]

PROJECT_MODULES = [
    "simulation.class_simulation",
    "data_storage.combine_files_post_storage",
    "scores.run_all_score_calculations",
    "scores.collision_scores",
    "scores.local_polarization_score",
    "plotting.visualizer",
    "supporting_files.utilities",
]


def grid_size(sweeper_params, extra_overrides=()):
    """Number of grid points the Optuna GridSampler will visit.

    Uses the sweeper's own parser: config params first, then the command-line
    overrides, so key=choice(v) on the command line shrinks that key to one value.

    A plain key=value of a grid key is refused: hydra-optuna-sweeper 1.2 builds
    the GridSampler before it drops fixed keys, so the grid keeps every value of
    that key and its trials are repeated with the fixed value.
    """
    from hydra_plugins.hydra_optuna_sweeper._impl import create_params_from_overrides
    from optuna.distributions import CategoricalDistribution

    arguments = [f"{k}={v}" for k, v in sweeper_params.items()] + list(extra_overrides)
    distributions, fixed = create_params_from_overrides(arguments)
    clash = sorted(set(distributions) & set(fixed))
    if clash:
        raise ValueError(
            f"fixed override of a grid parameter: {', '.join(clash)}. "
            "Write it as key=choice(value) so the grid shrinks."
        )
    n = 1
    for name, dist in distributions.items():
        if not isinstance(dist, CategoricalDistribution):
            raise ValueError(f"{name}: only choice(...) is counted, got {dist}")
        n *= len(dist.choices)
    return n


def available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count()


def main(extra_overrides):
    os.chdir(REPO)
    sys.path.extend(PROJECT_PATHS)
    failures = []

    print(f"python   {sys.version.split()[0]}  ({sys.executable})")
    print(f"host     {platform.node()}  cpus available: {available_cpus()}")
    print(f"slurm    job {os.environ.get('SLURM_JOB_ID', '-')}, "
          f"cpus-per-task {os.environ.get('SLURM_CPUS_PER_TASK', '-')}")

    for name in THIRD_PARTY + PROJECT_MODULES:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "")
            print(f"ok       {name} {version}")
        except Exception:
            failures.append(name)
            print(f"FAILED   {name}")
            traceback.print_exc()

    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        # registered at import time by run_simulation_for_optima.py
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        OmegaConf.register_new_resolver(
            "div", lambda a, b: float(a) / float(b), replace=True
        )
        with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
            cfg = compose(config_name=CONFIG_NAME, return_hydra_config=True)
        OmegaConf.resolve(cfg.agents)
        OmegaConf.resolve(cfg.arena)
        sweeper = cfg.hydra.sweeper
        n_grid = grid_size(sweeper.params, extra_overrides)
        print(f"ok       config {CONFIG_NAME}: sweeper {sweeper._target_.split('.')[-1]}, "
              f"sampler {sweeper.sampler._target_.split('.')[-1]}, "
              f"grid {n_grid} points (n_trials in config: {sweeper.n_trials})")
        if extra_overrides:
            print(f"         with overrides: {' '.join(extra_overrides)}")
    except Exception:
        failures.append(f"config {CONFIG_NAME}")
        print(f"FAILED   config {CONFIG_NAME}")
        traceback.print_exc()

    if failures:
        print(f"\n{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("\nenvironment OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
