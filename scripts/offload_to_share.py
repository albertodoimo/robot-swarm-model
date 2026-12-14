"""Copy finished sweep results to the group share and free local disk space.

For every finished job of a sweep it copies
  * the job folder (CSVs, parameters_used.json, .hydra/; leftover pickles are skipped)
  * data_file_storage/history_job_number_<N>.pkl.gz (the big file, ~50 MB each)
to <dest>/<sweep folder name>/ with the same layout. With --move, the local
history file is deleted once its copy on the share has the same size (and the same
sha256 with --checksum). Job folders stay local: they are small and the analysis
reads their CSVs.

A job counts as finished only if it has a summary_dataframe_*.csv and none of its
files changed in the last --min-age-minutes, so it is safe to run during a sweep.
Re-running is cheap: files already on the share with the same size are skipped.

The share must be mounted in the desktop session (open it once in Files):
smb://files.uni-konstanz.de/agbeleyur/ -> /run/user/<uid>/gvfs/...
All reads and writes on the share go through `gio` (about 2x faster than the gvfs
mount, and sizes come from the server: the mount can report stale sizes for a
few seconds after a file is overwritten).

Usage (dry run by default, nothing is copied or deleted):
    python scripts/offload_to_share.py optimization_results_2026_12_7
    python scripts/offload_to_share.py optimization_results_2026_12_7 --copy
    python scripts/offload_to_share.py optimization_results_2026_12_7 --move
"""

import argparse
import hashlib
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote, urlparse

DEFAULT_DEST = "smb://files.uni-konstanz.de/agbeleyur/Alberto/Simulations"
PICKLE_SUFFIXES = (".pkl", ".pkl.gz")


class Share:
    """One folder on the share, reachable both as smb:// URI and as gvfs mount path."""

    def __init__(self, uri: str):
        u = urlparse(uri.rstrip("/"))
        if u.scheme != "smb" or not u.netloc:
            raise ValueError(f"expected smb://server/share/..., got {uri}")
        share, _, rest = u.path.lstrip("/").partition("/")
        self.uri = f"smb://{u.netloc}/{share}" + (f"/{quote(rest)}" if rest else "")
        mount = Path(f"/run/user/{os.getuid()}/gvfs/smb-share:server={u.netloc},share={share}")
        self.path = mount / rest if rest else mount
        self.mount = mount

    def child(self, *parts: str) -> str:
        return f"{self.uri}/{quote('/'.join(parts))}"


def gio(*args) -> str:
    res = subprocess.run(["gio", *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"gio {args[0]} {args[-1]}: {res.stderr.strip()}")
    return res.stdout


def gio_mkdir(folder_uri: str):
    # the smb backend answers "File exists" even with -p
    res = subprocess.run(["gio", "mkdir", "-p", folder_uri], capture_output=True, text=True)
    if res.returncode != 0 and "File exists" not in res.stderr:
        raise RuntimeError(f"gio mkdir {folder_uri}: {res.stderr.strip()}")


def remote_sizes(folder_uri: str) -> dict:
    """name -> size of the regular files in a share folder ({} if it does not exist)."""
    res = subprocess.run(["gio", "list", "-l", folder_uri], capture_output=True, text=True)
    if res.returncode != 0:
        if "No such file" in res.stderr:
            return {}
        raise RuntimeError(f"gio list {folder_uri}: {res.stderr.strip()}")
    sizes = {}
    for line in res.stdout.splitlines():
        name, size, kind = line.rsplit("\t", 2)
        if kind == "(regular)":
            sizes[name] = int(size)
    return sizes


def remote_size(file_uri: str):
    res = subprocess.run(
        ["gio", "info", "-a", "standard::size", file_uri], capture_output=True, text=True
    )
    if res.returncode != 0:
        if "No such file" in res.stderr:
            return None
        raise RuntimeError(f"gio info {file_uri}: {res.stderr.strip()}")
    for line in res.stdout.splitlines():
        if line.strip().startswith("standard::size:"):
            return int(line.split(":")[-1])
    raise RuntimeError(f"gio info {file_uri}: no size in output")


def sha256_local(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_remote(file_uri: str) -> str:
    h = hashlib.sha256()
    with subprocess.Popen(["gio", "cat", file_uri], stdout=subprocess.PIPE) as p:
        for block in iter(lambda: p.stdout.read(8 << 20), b""):
            h.update(block)
    if p.returncode != 0:
        raise RuntimeError(f"gio cat {file_uri} failed")
    return h.hexdigest()


def finished_jobs(sweep_dir: Path, min_age_s: float):
    now = time.time()
    done, running, recent = [], 0, 0
    for job_dir in sweep_dir.iterdir():
        if not (job_dir.is_dir() and job_dir.name.isdigit()):
            continue
        if not any(job_dir.glob("summary_dataframe_*.csv")):
            running += 1
            continue
        newest = max(f.stat().st_mtime for f in job_dir.iterdir())
        if now - newest < min_age_s:
            recent += 1
            continue
        done.append(job_dir)
    done.sort(key=lambda p: int(p.name))
    return done, running, recent


def sync_folder(local_files, dest_uri: str):
    """Copy the files whose size differs on the share; return bytes copied."""
    if not local_files:
        return 0
    remote = remote_sizes(dest_uri)
    todo = [f for f in local_files if remote.get(f.name) != f.stat().st_size]
    if todo:
        if not remote:
            gio_mkdir(dest_uri)
        gio("copy", *[str(f) for f in todo], dest_uri)  # overwrites by default
        remote = remote_sizes(dest_uri)
        bad = [f.name for f in todo if remote.get(f.name) != f.stat().st_size]
        if bad:
            raise RuntimeError(f"size mismatch on share for {bad} in {dest_uri}")
    return sum(f.stat().st_size for f in todo)


def offload_job(job_dir: Path, dest: Share, sweep_name: str, move: bool, checksum: bool):
    """Returns (bytes copied, bytes freed locally)."""
    copied = 0
    top = [
        f
        for f in job_dir.iterdir()
        if f.is_file() and not f.name.endswith(PICKLE_SUFFIXES)
    ]
    copied += sync_folder(top, dest.child(sweep_name, job_dir.name))
    hydra = job_dir / ".hydra"
    if hydra.is_dir():
        files = [f for f in hydra.iterdir() if f.is_file()]
        copied += sync_folder(files, dest.child(sweep_name, job_dir.name, ".hydra"))

    hist = job_dir.parent / "data_file_storage" / f"history_job_number_{job_dir.name}.pkl.gz"
    if not hist.exists():
        return copied, 0
    size = hist.stat().st_size
    dest_uri = dest.child(sweep_name, "data_file_storage", hist.name)
    if remote_size(dest_uri) != size:
        gio_mkdir(dest.child(sweep_name, "data_file_storage"))
        # write under a temporary name so an interrupted copy never looks complete
        part_uri = dest_uri + ".part"
        gio("copy", str(hist), part_uri)
        gio("move", part_uri, dest_uri)
        copied += size
    # checked on the server right before deleting anything locally
    if remote_size(dest_uri) != size:
        raise RuntimeError(f"size mismatch on share for {hist.name}")
    if checksum and sha256_local(hist) != sha256_remote(dest_uri):
        raise RuntimeError(f"checksum mismatch on share for {hist.name}")

    if move:
        hist.unlink()
        return copied, size
    return copied, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sweep_dir", type=Path, help="local sweep output folder")
    parser.add_argument("--dest", default=DEFAULT_DEST, help=f"default {DEFAULT_DEST}")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--copy", action="store_true", help="copy, keep local files")
    mode.add_argument(
        "--move", action="store_true", help="copy, then delete local history files"
    )
    parser.add_argument(
        "--checksum",
        action="store_true",
        help="also compare sha256 before deleting (reads every file back, ~2x slower)",
    )
    parser.add_argument("--workers", type=int, default=4, help="parallel copies (default 4)")
    parser.add_argument(
        "--min-age-minutes",
        type=float,
        default=60,
        help="skip jobs with files changed more recently than this (default 60)",
    )
    args = parser.parse_args()

    sweep_dir = args.sweep_dir.resolve()
    if not sweep_dir.is_dir():
        parser.error(f"not a folder: {sweep_dir}")
    dest = Share(args.dest)
    if not dest.mount.is_dir():
        sys.exit(
            f"share not mounted at {dest.mount}\n"
            f"open {args.dest} once in the Files app (or: gio mount {args.dest}) and retry"
        )

    jobs, running, recent = finished_jobs(sweep_dir, args.min_age_minutes * 60)
    storage = sweep_dir / "data_file_storage"
    hist_bytes = sum(
        (storage / f"history_job_number_{j.name}.pkl.gz").stat().st_size
        for j in jobs
        if (storage / f"history_job_number_{j.name}.pkl.gz").exists()
    )
    n_hist = sum((storage / f"history_job_number_{j.name}.pkl.gz").exists() for j in jobs)
    try:
        st = os.statvfs(dest.mount)
        free = f"{st.f_bavail * st.f_frsize / 1e9:.0f} GB free"
    except OSError:
        free = "free space unknown"

    print(f"destination: {args.dest}/{sweep_dir.name} ({free})")
    print(f"finished jobs: {len(jobs)}, with local history: {n_hist} ({hist_bytes / 1e9:.1f} GB)")
    print(f"skipped, no summary yet (running/crashed): {running}")
    print(f"skipped, changed in last {args.min_age_minutes:g} min: {recent}")
    print(f"rough time at ~70 MB/s: {hist_bytes / 70e6 / 60:.0f} min")

    if not (args.copy or args.move):
        print("\ndry run: nothing copied. Use --copy, or --move to also free local space.")
        return

    for top in sweep_dir.iterdir():  # sweep-level files such as multirun.yaml
        if top.is_file():
            sync_folder([top], dest.child(sweep_dir.name))

    lock = threading.Lock()
    copied = freed = n_done = 0
    failed = []
    start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(offload_job, j, dest, sweep_dir.name, args.move, args.checksum): j
            for j in jobs
        }
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                c, f = fut.result()
                with lock:
                    copied += c
                    freed += f
            except Exception as e:  # keep going; the local file is kept for this job
                failed.append(job.name)
                print(f"job {job.name}: FAILED, local files kept: {e}", flush=True)
            n_done += 1
            if n_done % 50 == 0 or n_done == len(jobs):
                dt = time.time() - start
                print(
                    f"{n_done}/{len(jobs)} jobs, copied {copied / 1e9:.1f} GB "
                    f"({copied / 1e6 / dt:.0f} MB/s), freed {freed / 1e9:.1f} GB",
                    flush=True,
                )

    print(f"\ndone: copied {copied / 1e9:.1f} GB, freed {freed / 1e9:.1f} GB locally")
    if failed:
        print(f"{len(failed)} jobs failed (re-run to retry): {' '.join(sorted(failed, key=int))}")
        sys.exit(1)


if __name__ == "__main__":
    main()
