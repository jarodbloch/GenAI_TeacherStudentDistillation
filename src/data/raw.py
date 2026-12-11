"""Raw dataset import: download every dataset we use, pinned to a fixed Hub revision.

Raw files are saved exactly as `datasets.load_dataset` returns them (original columns,
rows and split names; value types follow each dataset card's declared schema, e.g.
amc23's float answers 27.0 become the string "27" — no information is lost) as JSONL at

    data/raw/<name>/<config>/<split>.jsonl

and every file is recorded in data/raw/manifest.json with its revision, row count and
sha256. Serialisation is deterministic, so the manifest is committed to git: if your
download differs from a teammate's, `git diff data/raw/manifest.json` shows it. Turning these files into the
shared record format happens in a later processing step, not here.

Usage:
    python -m src.data.raw                       # download everything missing
    python -m src.data.raw --only gsm8k math     # just some datasets
    python -m src.data.raw --force               # re-download everything
    python -m src.data.raw --verify              # check files against the manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "data" / "raw"
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class RawSpec:
    """One Hugging Face dataset (possibly several configs) to import."""

    name: str  # local directory name
    repo: str  # Hugging Face dataset repo id
    revision: str  # pinned commit sha
    role: str  # "train", "eval", or "train+eval"
    configs: tuple[str | None, ...] = (None,)
    data_files: dict[str, str] | None = None  # for repos without builder configs
    expected_rows: dict[str, int] = field(default_factory=dict)  # split -> total rows over configs
    notes: str = ""


MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)

REGISTRY: tuple[RawSpec, ...] = (
    RawSpec(
        name="gsm8k",
        repo="openai/gsm8k",
        revision="740312add88f781978c0658806c59bc2815b9866",
        role="train+eval",
        configs=("main",),
        expected_rows={"train": 7473, "test": 1319},
        notes="Final answer follows '####' in the `answer` field.",
    ),
    RawSpec(
        name="math",
        repo="EleutherAI/hendrycks_math",
        revision="21a5633873b6a120296cce3e2df9d5550074f4a3",
        role="train+eval",
        configs=MATH_SUBJECTS,
        expected_rows={"train": 7500, "test": 5000},
        notes="Mirror of hendrycks/competition_math (removed from the Hub). "
        "Answer is the last \\boxed{} in `solution`. Full 5k test kept in case we "
        "evaluate on it instead of MATH-500.",
    ),
    RawSpec(
        name="math500",
        repo="HuggingFaceH4/MATH-500",
        revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        role="eval",
        expected_rows={"test": 500},
        notes="Subset of the MATH test set; has a clean `answer` column.",
    ),
    RawSpec(
        name="gsm_symbolic",
        repo="apple/GSM-Symbolic",
        revision="93b5b3758d9d9841ffe81d6cd2ae2b030685b078",
        role="eval",
        configs=("main", "p1", "p2"),
        expected_rows={"test": 5000 + 5000 + 2500},
        notes="Eval only (contains a training-corpus canary; license CC-BY-NC-ND-4.0). "
        "main = GSM8K templates; p1/p2 add one/two extra clauses.",
    ),
    RawSpec(
        name="amc23",
        repo="math-ai/amc23",
        revision="80815d37005feb82cd7f8fbc6901d5d3eff43057",
        role="eval",
        expected_rows={"test": 40},
    ),
    RawSpec(
        name="aime22_24",
        repo="AI-MO/aimo-validation-aime",
        revision="13f9e12f613e720c2a2b2f345dd04b998a29494d",
        role="eval",
        expected_rows={"train": 90},
        notes="Published under a 'train' split but used for evaluation only.",
    ),
    RawSpec(
        name="olympiadbench",
        repo="Hothan/OlympiadBench",
        revision="91184b52131e7fc9455fef848035173aea8cc01a",
        role="eval",
        data_files={"test": "OlympiadBench/OE_TO_maths_en_COMP/OE_TO_maths_en_COMP.parquet"},
        expected_rows={"test": 674},
        notes="English, text-only, open-ended math subset. `final_answer` is a list.",
    ),
    RawSpec(
        name="aime25",
        repo="math-ai/aime25",
        revision="563bb8404243c5f09de6ec262f2db674fe5bce9b",
        role="eval",
        expected_rows={"test": 30},
    ),
    RawSpec(
        name="aime26",
        repo="math-ai/aime26",
        revision="79037aebdb6580008fb960d17cb21fd3099083e3",
        role="eval",
        expected_rows={"test": 30},
    ),
)

SPECS_BY_NAME = {s.name: s for s in REGISTRY}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_jsonable(value):
    """Make Arrow/NumPy values JSON-serialisable without changing their content."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Unsupported value of type {type(value).__name__} in raw data")


def _write_jsonl(rows, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(_to_jsonable(row), ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    tmp.replace(path)
    return n


def load_manifest(out_dir: Path) -> dict:
    path = out_dir / MANIFEST_NAME
    if path.exists():
        return json.loads(path.read_text())
    return {"files": {}}


def save_manifest(manifest: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _is_current(entry: dict | None, spec: RawSpec, path: Path) -> bool:
    return (
        entry is not None
        and entry["repo"] == spec.repo
        and entry["revision"] == spec.revision
        and path.exists()
        and _sha256(path) == entry["sha256"]
    )


def download_spec(spec: RawSpec, out_dir: Path, manifest: dict, force: bool = False) -> None:
    """Download all configs/splits of one dataset and record them in `manifest`."""
    from datasets import load_dataset  # imported lazily so --verify works without it

    totals: dict[str, int] = {}
    for config in spec.configs:
        config_dir = config or "default"
        # Skip the config only if every file previously recorded for it is still current.
        known = {
            k: v
            for k, v in manifest["files"].items()
            if k.startswith(f"{spec.name}/{config_dir}/")
        }
        if not force and known and all(
            _is_current(v, spec, out_dir / k) for k, v in known.items()
        ):
            for k, v in known.items():
                totals[v["split"]] = totals.get(v["split"], 0) + v["rows"]
            print(f"  [skip] {spec.name}/{config_dir} (up to date)")
            continue

        ds = load_dataset(spec.repo, config, revision=spec.revision, data_files=spec.data_files)
        for split, split_ds in ds.items():
            rel = f"{spec.name}/{config_dir}/{split}.jsonl"
            path = out_dir / rel
            n = _write_jsonl(split_ds, path)
            manifest["files"][rel] = {
                "dataset": spec.name,
                "repo": spec.repo,
                "revision": spec.revision,
                "config": config,
                "split": split,
                "rows": n,
                "columns": list(split_ds.column_names),
                "sha256": _sha256(path),
            }
            totals[split] = totals.get(split, 0) + n
            print(f"  [ok]   {rel}: {n} rows")

    for split, expected in spec.expected_rows.items():
        got = totals.get(split, 0)
        if got != expected:
            raise ValueError(
                f"{spec.name}: expected {expected} rows in split '{split}', got {got}"
            )
    extra = set(totals) - set(spec.expected_rows)
    if spec.expected_rows and extra:
        raise ValueError(f"{spec.name}: unexpected splits {sorted(extra)}")


def verify(out_dir: Path) -> list[str]:
    """Return a list of problems with the files on disk; empty means everything matches."""
    manifest = load_manifest(out_dir)
    problems = []
    for spec in REGISTRY:
        entries = {k: v for k, v in manifest["files"].items() if v["dataset"] == spec.name}
        if not entries:
            problems.append(f"{spec.name}: not downloaded")
            continue
        totals: dict[str, int] = {}
        for rel, entry in entries.items():
            path = out_dir / rel
            if not path.exists():
                problems.append(f"{rel}: missing")
            elif entry["revision"] != spec.revision:
                problems.append(f"{rel}: revision {entry['revision'][:8]} != pinned {spec.revision[:8]}")
            elif _sha256(path) != entry["sha256"]:
                problems.append(f"{rel}: sha256 mismatch")
            totals[entry["split"]] = totals.get(entry["split"], 0) + entry["rows"]
        if spec.expected_rows and totals != spec.expected_rows:
            problems.append(f"{spec.name}: row counts {totals} != expected {spec.expected_rows}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument("--only", nargs="+", choices=sorted(SPECS_BY_NAME), help="datasets to fetch")
    parser.add_argument("--force", action="store_true", help="re-download even if up to date")
    parser.add_argument("--verify", action="store_true", help="only verify files against the manifest")
    args = parser.parse_args(argv)

    if args.verify:
        problems = verify(args.out)
        for p in problems:
            print(f"  [bad]  {p}")
        print("all raw data verified" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0

    specs = [SPECS_BY_NAME[n] for n in args.only] if args.only else list(REGISTRY)
    manifest = load_manifest(args.out)
    for spec in specs:
        print(f"{spec.name}  ({spec.repo}@{spec.revision[:8]})")
        try:
            download_spec(spec, args.out, manifest, force=args.force)
        finally:
            save_manifest(manifest, args.out)  # keep progress even if a later dataset fails
    return 0


if __name__ == "__main__":
    sys.exit(main())
