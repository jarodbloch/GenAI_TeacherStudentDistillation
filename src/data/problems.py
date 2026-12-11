"""Shared problem record format and loaders for processed data.

Every dataset is converted (by `src.data.process`) into JSONL files of `Problem`
records under data/processed/<set>.jsonl. Downstream code (trace generation,
training, evaluation) should only ever read data through `load_problems`.

    from src.data.problems import load_problems, TRAIN_SETS, EVAL_SETS
    train = load_problems(*TRAIN_SETS)
    aime = load_problems("aime25", "aime26")

Conventions every set follows (enforced in src.data.process):
  problem   The source's question string, byte-for-byte (not even stripped). Some sets
            vary inputs on purpose for robustness testing (e.g. GSM-Symbolic), so the
            pipeline never edits it. It contains no instructions or answer hints; the
            prompt template is added at prompt-formatting time.
  answer    The parsed final answer: no `$...$` or `\\boxed{}` wrapper, whitespace runs
            collapsed to one space. Integer answers have no leading zeros ('033' -> '33');
            GSM-style decimal answers have no trailing zeros ('50.0' -> '50').
  solution  The source's reference solution, verbatim, or None (amc23, aime25, aime26
            have none). GSM8K solutions still contain their <<calc>> annotations.
  id        "<set family>/<within-set key>", unique across all sets. Val problems keep
            their original train id (e.g. "math_train/algebra/51" with split "val").
  meta      Dataset-specific extras. Shared keys mean the same thing everywhere they
            appear: `subject` (snake_case) / `type` / `level` (int or None) for MATH
            sets; `year` for competitions.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# Processed set names, grouped by role.
TRAIN_SETS = ("gsm8k_train", "math_train")
VAL_SETS = ("gsm8k_val", "math_val")
EVAL_SETS = (
    "gsm8k_test",
    "math500",
    "math_test",  # full 5k MATH test; superset of math500
    "gsm_symbolic_main",
    "gsm_symbolic_p1",
    "gsm_symbolic_p2",
    "amc23",
    "aime22_24",
    "olympiadbench",
    "aime25",
    "aime26",
)
ALL_SETS = TRAIN_SETS + VAL_SETS + EVAL_SETS


@dataclass
class Problem:
    id: str  # globally unique, stable, encodes origin: "<dataset>_<orig split>/<...>"
    source: str  # processed set family, e.g. "gsm8k", "math", "aime25"
    split: str  # our split: "train" | "val" | "test"
    problem: str  # question text shown to the model
    answer: str  # reference final answer (string; equivalence is the grader's job)
    solution: str | None = None  # reference solution, if the dataset has one
    meta: dict = field(default_factory=dict)  # dataset-specific extras (level, subject, ...)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Problem":
        return cls(**d)


def write_problems(problems: list[Problem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def read_problems(path: Path) -> list[Problem]:
    with path.open(encoding="utf-8") as f:
        return [Problem.from_dict(json.loads(line)) for line in f]


def load_problems(*names: str, processed_dir: Path = PROCESSED_DIR) -> list[Problem]:
    """Load one or more processed sets, concatenated in the order given."""
    if not names:
        raise ValueError("name at least one set, e.g. load_problems(*TRAIN_SETS)")
    out: list[Problem] = []
    for name in names:
        if name not in ALL_SETS:
            raise KeyError(f"unknown set {name!r}; choose from {ALL_SETS}")
        path = processed_dir / f"{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run `python -m src.data.process`")
        out.extend(read_problems(path))
    return out
