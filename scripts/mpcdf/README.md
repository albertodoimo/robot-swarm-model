# Running the simulation on MPCDF Viper

Step-by-step guide to run the Optuna grid sweep (`run_simulation_for_optima.py` with
`optimization_config.yaml`) on the Viper-CPU nodes and copy the CSV results back to
your PC. The same scripts also run on Raven (see [Raven](#running-on-raven-instead)).

| Step | Where | Command |
|---|---|---|
| 0. Push the code | your PC | `git push` |
| 1. Log in | your PC | `ssh -J <user>@gate1.mpcdf.mpg.de <user>@viper03i.mpcdf.mpg.de` |
| 2. Get the code | Viper login node | `git clone …` / `git pull` |
| 3. Install the environment | Viper login node | `bash scripts/mpcdf/setup_env.sh` |
| 4. Verify on a compute node | Viper login node | `sbatch scripts/mpcdf/verify.sbatch` |
| 5. Run the sweep | Viper login node | `sbatch scripts/mpcdf/sweep.sbatch` |
| 6. Monitor | Viper login node | `squeue --me`, `tail -f` the log |
| 7. Fetch the CSVs | your PC | `bash scripts/mpcdf/fetch_results.sh …` |

Run every command from the repository root. The code finds its modules and data
through relative paths.

---

## What to know about Viper first

- **Use Viper-CPU, not Viper-GPU.** The simulation is NumPy/SciPy and never uses a GPU.
  The two have separate login nodes and file systems.
- **Node size.** A node has 128 cores (AMD Genoa) and 512 GB RAM, of which
  480,000 MB can be requested. The sweep runs 128 trials at once.
- **Internet only on login nodes.** Installing packages (`setup_env.sh`) has to
  happen on a login node. Jobs run offline from the installed `.venv`.
- **Login.** Logging in needs your MPCDF password plus an OTP (2FA). SSH keys are
  not allowed. From outside the MPG network, go through the gateway
  `gate1.mpcdf.mpg.de` (or `gate2`).
- **File systems**

  | Path | Used for | Rules |
  |---|---|---|
  | `/u/<user>/robot-swarm-model` | code and `.venv` | permanent, quota 1 TB / 256K files (`.venv` uses about 27K) |
  | `/ptmp/<user>/swarm_runs/` | sweep output, job logs | no quota, but **files unused for 12 weeks are deleted** |
  | `/ptmp/<user>/uv-cache/` | uv download cache | can be deleted at any time |

- **Limits.** 24 h maximum per job, at most 8 running jobs.
- **Viper is separate from Raven.** Clone the repository and run `setup_env.sh` again
  on Viper; don't copy the `.venv` from Raven.

---

## 0. Push the code (your PC)

The cluster gets the code from GitHub, so commit and push everything the run
should use first: scoring changes, config edits, and `pyproject.toml` / `uv.lock`.

```bash
git status            # anything not committed will NOT be on Viper
git push origin main
```

The sweep writes the commit hash and any uncommitted files it finds into
`run_info.txt`, so every result can be traced back to its code.

## 1. Log in (your PC)

```bash
ssh -J <user>@gate1.mpcdf.mpg.de <user>@viper03i.mpcdf.mpg.de
```

`viper03i` to `viper06i` give each user more cores and memory than
`viper01i/02i`, which makes `uv sync` faster. You are asked for your password and an OTP.
<!--  To enter them only once per day, add this to `~/.ssh/config` on your PC:

```
Host gate1.mpcdf.mpg.de viper*.mpcdf.mpg.de raven*.mpcdf.mpg.de
    User <user>
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 8h
``` -->

## 2. Get the code (Viper login node)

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

## 3. Install the environment (Viper login node)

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

full grid: 1680 trials, 128 workers per node
  one node:            ~… h
  split over 5 nodes:  ~… h each (336 trials per job, see the split loop in scripts/mpcdf/sweep.sbatch)
-> both fit the 24 h limit
```

and, under `== 4/4 memory`, the peak memory of one worker, which should be below
the budget printed there (3750 MB per trial with 128 workers).

For reference, the verify run on Raven (job 34389085) measured a mean of 12.5 min, a
slowest trial of 17.9 min and a peak of 3.3 GB per worker. If Viper's cores are about as
fast, expect roughly **3 h on one node**, or **1 h per job when split over 5 nodes**.
Only the verify job gives the real numbers.

Each trial takes as long as it takes to cover `DISTANCE_CAP`, or stops at
`MAX_TIME_FOR_DISTANCE_RUN`. The 8 trials are random grid points. The sweep hands
all trials to the 128 workers at once, and each worker takes the next trial as soon
as it is free. The projection is therefore (trials × mean trial) / workers, plus
one slowest trial for the last trials still running at the end.

## 5. Run the sweep

### Full grid in one job (default)

```bash
sbatch scripts/mpcdf/sweep.sbatch
# or with your own run name:
sbatch --export=ALL,NAME=grid_force_3 scripts/mpcdf/sweep.sbatch
```

This takes one whole CPU node (128 cores) for up to 24 h. The output goes to
`/ptmp/$USER/swarm_runs/<NAME>_<jobid>/`. When the sweep finishes, the job:

- merges scores and parameters into `summary_all_jobs.csv`, using
  `add_parameters_to_summary.py`. Trials that travelled less than 5 m (crashed)
  are left out.
- deletes leftover pickles inside the trial folders, using `cleanup_job_pickles.py`

### Faster: split over several nodes

One job per `arena.seed` value, 5 jobs of 336 trials each, all running at the same
time (Viper allows 8 running jobs). Use the seeds listed in `optimization_config.yaml`:

```bash
for s in 134 2345 34655 678 543; do
    sbatch --export=ALL,NAME=grid_seed$s,EXTRA_OVERRIDES="arena.seed=choice($s)" \
        scripts/mpcdf/sweep.sbatch
done
```

Every job then has the same mix of slow and fast trials, so they end at about the
same time. Splitting by `SLOW_SPEED` would put all the trials that
run to `MAX_TIME_FOR_DISTANCE_RUN` into the same job. The total CPU time is the same
as one big job, but 5 whole nodes can take longer to get through the queue.

Write the value as `choice(134)`, **not** `134`. With a plain value the Optuna grid
does not shrink: every trial would be repeated with the same value. The job refuses
that form before it starts.

`EXTRA_OVERRIDES` accepts any Hydra overrides, separated by spaces, for example
`"arena.NUM_BATS=10 agents.CALL_RATE=choice(3,4)"`. Check the grid size first:

```bash
.venv/bin/python scripts/mpcdf/check_env.py "arena.seed=choice(134)" | grep grid
```

Fetch all parts at once; they are merged into `summary_all_runs.csv`, see step 7.

### More memory or fewer workers

If verify shows that one worker needs more memory than the budget:

- request a bigger node (90 Viper nodes have 768 GB):
  `sbatch --mem=730000 scripts/mpcdf/sweep.sbatch`, or
- lower `--cpus-per-task` to run fewer trials at once:
  `sbatch --cpus-per-task=96 scripts/mpcdf/sweep.sbatch`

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
├── data_file_storage/        history_job_number_<n>.pkl.gz, 10-200 MB per trial
└── run_info.txt              commit, overrides, package versions
```

## 7. Fetch the CSVs (your PC)

From the repository root on your PC:

```bash
bash scripts/mpcdf/fetch_results.sh <user> ./viper_results <NAME>_<jobid>
# split run, all parts in one connection, merged into summary_all_runs.csv:
bash scripts/mpcdf/fetch_results.sh <user> ./viper_results grid_seed134_<id> grid_seed2345_<id> …
```

This copies only `*.csv`, `*.json`, `run_info.txt` and `.hydra/`. The histories in
`data_file_storage/` stay on Viper. Re-running only copies what changed, so you can
also fetch partial results while the sweep runs.

Options, set as environment variables:

- `RSYNC_OPTS=--dry-run`: show what would be copied
- `MPCDF_GATE=`: skip the gateway when you are inside the MPG network
- `MPCDF_HOST=raven01i.mpcdf.mpg.de`: fetch from Raven

Then plot locally as usual:

```bash
uv run python plot_pareto_from_csv.py ./viper_results/<run>/summary_all_jobs.csv
```

## 8. Optional: order scores (on Viper)

`add_order_scores.py` reads the trial histories, which stay on Viper. Run it there as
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
| Job killed with `OUT_OF_MEMORY` | Fewer workers (`--cpus-per-task`) or `--mem=730000`, see step 5. |
| Job hit the 24 h limit | Use the split run. Finished trials keep their CSVs, so merge them with `add_parameters_to_summary.py <run> --min-age-minutes 0`. |
| `merge failed` in verify | All 8 trials travelled less than 5 m, so the merge skipped them. Check the scores in the trial folders. |
| Code changes not used on Viper | They were not pushed, or there was no `git pull`. Check `commit` in `run_info.txt`. |

## Running on Raven instead

Everything above works on Raven's CPU nodes (72 Intel cores, 240 GB usable), with
these changes:

- log in to `raven03i.mpcdf.mpg.de` (via `gate1.mpcdf.mpg.de`)
- `sbatch --cpus-per-task=72 --mem=240000 … scripts/mpcdf/sweep.sbatch`
- `sbatch --export=ALL,WORKERS=72,NODE_MB=240000 scripts/mpcdf/verify.sbatch`
- `MPCDF_HOST=raven01i.mpcdf.mpg.de bash scripts/mpcdf/fetch_results.sh …`
- about half of Raven's nodes go in the third week of January 2027, the rest in
  Q2 2027. Fetch results right after a run.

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
