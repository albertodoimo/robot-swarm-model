# Running the simulation on MPCDF Raven

Step-by-step guide to run the Optuna grid sweep (`run_simulation_for_optima.py` with
`optimization_config.yaml`) on the Raven CPU nodes and copy the CSV results back to
your PC. The same scripts also run on Viper-CPU (see [Viper](#running-on-viper-instead)).

| Step | Where | Command |
|---|---|---|
| 0. Push the code | your PC | `git push` |
| 1. Log in | your PC | `ssh -J <user>@gate1.mpcdf.mpg.de <user>@raven03i.mpcdf.mpg.de` |
| 2. Get the code | Raven login node | `git clone …` / `git pull` |
| 3. Install the environment | Raven login node | `bash scripts/mpcdf/setup_env.sh` |
| 4. Verify on a compute node | Raven login node | `sbatch scripts/mpcdf/verify.sbatch` |
| 5. Run the sweep | Raven login node | `sbatch scripts/mpcdf/sweep.sbatch` |
| 6. Monitor | Raven login node | `squeue --me`, `tail -f` the log |
| 7. Fetch the CSVs | your PC | `bash scripts/mpcdf/fetch_results.sh …` |

Run every command from the repository root. The code finds its modules and data
through relative paths.

---

## What to know about Raven first

- **Use CPU nodes only.** The simulation is NumPy/SciPy and never uses a GPU. The
  scripts request no GPU, and GPU time is charged at 4× the CPU rate.
- **Node size.** A CPU node has 72 cores (Intel Ice Lake) and 256 GB RAM, of which
  240 GB is usable. The sweep runs 72 trials at once.
- **Internet only on login nodes.** Installing packages (`setup_env.sh`) has to
  happen on a login node. Jobs run offline from the installed `.venv`.
- **Login.** Logging in needs your MPCDF password plus an OTP (2FA). SSH keys are
  not allowed. From outside the MPG network, go through the gateway
  `gate1.mpcdf.mpg.de` (or `gate2`).
- **File systems**

  | Path | Used for | Rules |
  |---|---|---|
  | `/u/<user>/robot-swarm-model` | code and `.venv` | permanent, quota 2.5 TB / 1M files |
  | `/ptmp/<user>/swarm_runs/` | sweep output, job logs | no quota, but **files unused for 12 weeks are deleted** |
  | `/ptmp/<user>/uv-cache/` | uv download cache | can be deleted at any time |

- **Limits.** 24 h maximum per job, at most 8 running jobs.
- **Raven is being decommissioned.** About half its nodes go in the third week of
  January 2027, and the rest in Q2 2027. Run the sweep soon and fetch the results
  right after. Don't keep data you need only on Raven.

---

## 0. Push the code (your PC)

The cluster gets the code from GitHub, so commit and push everything the run
should use first: scoring changes, config edits, and `pyproject.toml` / `uv.lock`.

```bash
git status            # anything not committed will NOT be on Raven
git push origin main
```

The sweep writes the commit hash and any uncommitted files it finds into
`run_info.txt`, so every result can be traced back to its code.

## 1. Log in (your PC)

```bash
ssh -J <user>@gate1.mpcdf.mpg.de <user>@raven03i.mpcdf.mpg.de
```

`raven03i` and `raven04i` give each user more cores and memory than
`raven01i/02i`, which makes `uv sync` faster. You are asked for your password and an OTP.
<!--  To enter them only once per day, add this to `~/.ssh/config` on your PC:

```
Host gate1.mpcdf.mpg.de raven*.mpcdf.mpg.de viper*.mpcdf.mpg.de
    User <user>
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 8h
``` -->

## 2. Get the code (Raven login node)

First time, in your home directory:

```bash
cd /u/$USER
git clone https://github.com/albertodoimo/robot-swarm-model.git
cd robot-swarm-model
```

Later runs:

```bash
cd /u/$USER/robot-swarm-model && git pull
```

## 3. Install the environment (Raven login node)

```bash
bash scripts/mpcdf/setup_env.sh
```

What it does:

1. installs `uv` into `~/.local/bin` if it is missing
2. downloads Python 3.12 through uv (no `module load` needed)
3. `uv sync --frozen --no-dev`: installs exactly the versions in `uv.lock`, without
   Jupyter and pytest
4. runs `check_env.py`: imports every package and project module, builds the sweep
   config with Hydra, and prints the grid size
5. prints the `.venv` size and your `/u` quota
6. creates `/ptmp/$USER/swarm_runs/logs/`, where the jobs write their logs

It should end with `environment OK`. Run it again after a `git pull` that changes
`uv.lock`; it only installs what changed.

## 4. Verify on a compute node (about 15 min)

```bash
sbatch scripts/mpcdf/verify.sbatch
tail -f /ptmp/$USER/swarm_runs/logs/swarm_verify_<jobid>.out
```

A small shared job (8 cores, 64 GB, 1 h limit) that:

1. checks the environment again, offline, on a compute node
2. runs **8 real trials** in parallel, with the same command as the sweep
3. checks that each trial wrote `summary_dataframe_job_*.csv`, and merges them into
   `summary_all_jobs.csv`
4. prints the time and memory per trial, and **projects the full grid on one node**

What to look for at the end of the log:

```
8 trials: mean … min, slowest … min

full grid: 6720 trials, 72 workers -> 94 batches
  projected … h (slowest trial per batch), … h (mean trial per batch)
-> fits one job (24 h limit): sbatch scripts/mpcdf/sweep.sbatch
```

and, under `== 4/4 memory`, the peak memory of one worker, which should be below
the budget printed there (about 3.4 GB per trial with 72 workers).

For reference, on a laptop the slowest trial took 3.9 min and peaked at 1.8 GB, which
projects to about 6 h for the full grid. Raven cores are somewhat slower, so expect
more.

Each trial takes as long as it takes to cover `DISTANCE_CAP`, or stops at
`MAX_TIME_FOR_DISTANCE_RUN`. The 8 trials are random grid points. The projection
uses the slowest of them, because a batch of 72 trials waits for its slowest trial
before the next batch starts.

## 5. Run the sweep

### Full grid in one job (default)

```bash
sbatch scripts/mpcdf/sweep.sbatch
# or with your own run name:
sbatch --export=ALL,NAME=grid_force_3 scripts/mpcdf/sweep.sbatch
```

This takes one whole CPU node (72 cores) for up to 24 h. The output goes to
`/ptmp/$USER/swarm_runs/<NAME>_<jobid>/`. When the sweep finishes, the job:

- merges scores and parameters into `summary_all_jobs.csv`, using
  `add_parameters_to_summary.py`. Trials that travelled less than 10 m (crashed)
  are left out.
- deletes leftover pickles inside the trial folders, using `cleanup_job_pickles.py`

### Split run, if verify says it does not fit in 24 h

One job per repulsion threshold, 1344 trials each, all running at the same time:

```bash
for r in 99 102 105 108 111; do
    sbatch --export=ALL,NAME=grid_rep$r,EXTRA_OVERRIDES="agents.SPL_THRESHOLD_FOR_REPULSION=choice($r)" \
        scripts/mpcdf/sweep.sbatch
done
```

Write the value as `choice(99)`, **not** `99`. With a plain value the Optuna grid
does not shrink: every trial would be repeated 5 times with the same value. The job
refuses that form before it starts.

`EXTRA_OVERRIDES` accepts any Hydra overrides, separated by spaces, for example
`"arena.NUM_BATS=10 agents.CALL_RATE=choice(3,4)"`. Check the grid size first:

```bash
.venv/bin/python scripts/mpcdf/check_env.py "agents.SPL_THRESHOLD_FOR_REPULSION=choice(99)" | grep grid
```

### More memory or fewer workers

If verify shows that one worker needs more memory than the budget:

- add `#SBATCH --mem=500000` to `sweep.sbatch` (64 Raven nodes have 500 GB), or
- lower `--cpus-per-task` to run fewer trials at once:
  `sbatch --cpus-per-task=48 scripts/mpcdf/sweep.sbatch`

## 6. Monitor

```bash
squeue --me                                              # waiting (PD) or running (R)
tail -f /ptmp/$USER/swarm_runs/logs/swarm_sweep_<jobid>.out
ls /ptmp/$USER/swarm_runs/<run>/*/summary_dataframe_job_*.csv | wc -l   # trials done
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS     # after the job
scancel <jobid>                                          # stop a job
```

Errors from Python are in the matching `.err` file. You get an email when a job
ends or fails.

Output of one run:

```
/ptmp/<user>/swarm_runs/<NAME>_<jobid>/
├── 0/, 1/, …                 one folder per trial
│   ├── summary_dataframe_job_<n>_run<uuid>.csv
│   ├── timeseries_dataframe_job_<n>_run<uuid>.csv
│   ├── parameters_used.json
│   └── .hydra/               config and overrides of the trial
├── summary_all_jobs.csv      all trials, scores and parameters, one row each
├── data_file_storage/        history_job_number_<n>.pkl.gz, ~60 MB per trial (~400 GB in total)
├── study.db                  Optuna study
└── run_info.txt              commit, overrides, package versions
```

## 7. Fetch the CSVs (your PC)

From the repository root on your PC:

```bash
bash scripts/mpcdf/fetch_results.sh <user> ./raven_results <NAME>_<jobid>
# split run, all parts in one connection, merged into summary_all_runs.csv:
bash scripts/mpcdf/fetch_results.sh <user> ./raven_results grid_rep99_<id> grid_rep102_<id> …
```

This copies only `*.csv`, `*.json`, `run_info.txt` and `.hydra/`. The histories in
`data_file_storage/` stay on Raven. Re-running only copies what changed, so you can
also fetch partial results while the sweep runs.

Options, set as environment variables:

- `RSYNC_OPTS=--dry-run`: show what would be copied
- `MPCDF_GATE=`: skip the gateway when you are inside the MPG network
- `MPCDF_HOST=viper01i.mpcdf.mpg.de`: fetch from Viper

Then plot locally as usual:

```bash
uv run python plot_pareto_from_csv.py ./raven_results/<run>/summary_all_jobs.csv
```

## 8. Optional: order scores (on Raven)

`add_order_scores.py` reads the trial histories, which stay on Raven. Run it there as
a job (not on the login node) **before** fetching:

```bash
sbatch --time=12:00:00 --cpus-per-task=2 --mem=32G \
    -o /ptmp/$USER/swarm_runs/logs/order_scores_%j.out \
    --wrap 'source scripts/mpcdf/env.sh && $PY src/robot-swarm-model/io/post_processing_sweepers/add_order_scores.py \
        /ptmp/$USER/swarm_runs/<run> /ptmp/$USER/swarm_runs/<run>/summary_all_jobs.csv'
```

It writes `summary_all_jobs_order_scores.csv` next to the summary. If it is
stopped, it resumes where it left off. `fetch_results.sh` picks the new file up.

## 9. Clean up

When the results are safely on your PC or the group share:

```bash
rm -rf /ptmp/$USER/swarm_runs/<run>/data_file_storage   # the big history files
rm -rf /ptmp/$USER/swarm_runs/verify_*                  # verify runs
```

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `setup_env.sh` cannot download | You are in a job or on a compute node. Run it on a login node. |
| `sbatch: … No such file or directory` for the log | `/ptmp/$USER/swarm_runs/logs/` is missing. Run `setup_env.sh` once. |
| `submit from the repository root` | `cd /u/$USER/robot-swarm-model` before `sbatch`. |
| `fixed override of a grid parameter` | Write the override as `key=choice(value)`, see step 5. |
| Job killed with `OUT_OF_MEMORY` | Fewer workers (`--cpus-per-task`) or `--mem=500000`, see step 5. |
| Job hit the 24 h limit | Use the split run. Finished trials keep their CSVs, so merge them with `add_parameters_to_summary.py <run> --min-age-minutes 0`. |
| `merge failed` in verify | All 8 trials travelled less than 10 m, so the merge skipped them. Check the scores in the trial folders. |
| Code changes not used on Raven | They were not pushed, or there was no `git pull`. Check `commit` in `run_info.txt`. |

## Running on Viper instead

Everything above works on Viper-CPU (128 AMD cores, 512 GB per node), with these
changes:

- log in to `viper03i.mpcdf.mpg.de` (via `gate1.mpcdf.mpg.de`)
- `sbatch --cpus-per-task=128 scripts/mpcdf/sweep.sbatch` (53 batches instead of 94)
- `sbatch --export=ALL,WORKERS=128 scripts/mpcdf/verify.sbatch` for the projection
- `MPCDF_HOST=viper01i.mpcdf.mpg.de bash scripts/mpcdf/fetch_results.sh …`
- the `/u` quota on Viper is 1 TB and 256K files: `setup_env.sh` prints the `.venv` file count

## Files in this folder

| File | Runs on | Purpose |
|---|---|---|
| `env.sh` | everywhere (sourced) | paths, uv cache on /ptmp, one thread per process, offline in jobs |
| `setup_env.sh` | login node | install uv, Python 3.12 and `.venv`; check it |
| `check_env.py` | login or compute node | imports, Hydra config, grid size; exits 1 on failure |
| `verify.sbatch` | compute node (shared) | 8-trial test run, time/memory per trial, projection |
| `trial_stats.py` | anywhere | trial durations of a run and the full-grid projection |
| `sweep.sbatch` | compute node (whole node) | production sweep, merge, cleanup |
| `fetch_results.sh` | your PC | rsync of the CSV/JSON results |
