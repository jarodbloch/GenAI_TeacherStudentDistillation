"""Small shared helpers: config, jsonl io, run metadata, compute log."""

from __future__ import annotations

import csv
import getpass
import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
# $DISTILL_CONFIG picks the experiment for every module (set it in slurm/env.sh);
# default: the midway 8k MATH-only baseline.
DEFAULT_CONFIG = REPO_ROOT / (os.environ.get("DISTILL_CONFIG") or "configs/baseline.yaml")  # abs path wins


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_set_names(cfg: dict) -> list[str]:
    """`train_set` may be one set name or a list of them (e.g. [math_train, gsm8k_train])."""
    ts = cfg["train_set"]
    return [ts] if isinstance(ts, str) else list(ts)


def output_root(cfg: dict) -> Path:
    """Where large outputs go. $DISTILL_OUT overrides the config (point it at /work)."""
    return Path(os.environ.get("DISTILL_OUT") or cfg.get("output_root") or REPO_ROOT / "outputs")


def read_jsonl(path: str | Path) -> list[dict]:
    """Read JSONL; a truncated final line (job killed mid-write) is skipped, not fatal."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        # split on "\n" only: str.splitlines() also breaks at U+2028/U+0085/..., which appear
        # unescaped inside strings (we write ensure_ascii=False), e.g. in problem text
        lines = f.read().split("\n")
        while lines and not lines[-1].strip():
            lines.pop()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"[read_jsonl] skipping truncated last line of {path}")
            else:
                raise
    return rows


def repair_jsonl(path: str | Path) -> None:
    """Cut a half-written last line (job killed mid-write) so appends start on a clean line."""
    path = Path(path)
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        print(f"[repair_jsonl] dropping {len(data) - cut} bytes of a partial last line in {path}")
        with path.open("r+b") as f:
            f.truncate(cut)


def append_jsonl(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return ""


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_info(**extra) -> dict:
    """Everything needed to tell whether two numbers are comparable: code version (git),
    grader and prompt versions, library versions, hardware. Stored with every result."""
    from src.eval.grader import GRADER_VERSION, GSM_PRIMARY
    from src.prompts import prompt_hash

    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no", "--", "src", "configs")),
        "grader_version": GRADER_VERSION,
        "gsm_primary": GSM_PRIMARY,
        "prompt_hash": prompt_hash(),
        "versions": {k: _pkg_version(k) for k in
                     ("vllm", "torch", "transformers", "trl", "math-verify", "sympy")},
        "gpu": gpu_name(),
        "host": socket.gethostname(),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "user": getpass.getuser(),
        **extra,
    }


def sha256_text(s: str | None) -> str | None:
    return hashlib.sha256(s.encode()).hexdigest()[:16] if s is not None else None


def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"{torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}"
    except Exception:
        pass
    return "cpu"


class ComputeTimer:
    """Context manager: times a job and appends a row to logs/compute_<user>.csv (rubric 7)."""

    def __init__(self, job: str, notes: str = ""):
        self.job, self.notes = job, notes

    def __enter__(self):
        self.t0 = time.time()
        self.start = datetime.now().isoformat(timespec="seconds")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.seconds = time.time() - self.t0
        path = REPO_ROOT / "logs" / f"compute_{getpass.getuser()}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["job", "status", "gpu", "host", "slurm_job", "start", "hours", "notes"])
            w.writerow([
                self.job, "ok" if exc_type is None else f"failed:{exc_type.__name__}", gpu_name(),
                socket.gethostname(), os.environ.get("SLURM_JOB_ID", ""), self.start,
                round(self.seconds / 3600, 3), self.notes,
            ])
        return False
