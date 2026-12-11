"""Convert raw downloads (data/raw) into shared `Problem` records (data/processed).

Steps:
  1. Convert every raw dataset into `Problem` records (one converter per dataset).
  2. Clean training data: drop problems with an empty reference answer, problems that
     also appear in any eval set (exactly, or as a highly similar problem with the same
     answer; see `EvalIndex`), and exact duplicates within the training data.
  3. Hold out a seeded validation split from GSM8K train and MATH train.
  4. Write data/processed/<set>.jsonl and a deterministic manifest.json (committed to git).

Usage:
    python -m src.data.process                      # defaults: 250 + 250 val, seed 0
    python -m src.data.process --val-gsm8k 300 --val-math 300 --seed 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from src.data.answers import canonical_integer, gsm_final_answer, last_boxed, strip_dollars
from src.data.problems import ALL_SETS, PROCESSED_DIR, Problem, write_problems
from src.data.raw import DEFAULT_OUT as RAW_DIR
from src.data.raw import MATH_SUBJECTS, verify

MANIFEST_NAME = "manifest.json"


# --------------------------------------------------------------------------- helpers


def _rows(rel: str) -> list[dict]:
    with (RAW_DIR / rel).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


_ZERO_WIDTH = re.compile(r"[\u200b-\u200d\u2060\ufeff]")


def clean_answer(answer: str) -> str:
    """Collapse every whitespace run (incl. newlines and nbsp) to one space and trim."""
    return re.sub(r"\s+", " ", _ZERO_WIDTH.sub("", answer)).strip()


def normalize_text(text: str) -> str:
    """Key for duplicate/contamination matching: lowercase, collapsed whitespace."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _all_boxed(solution: str) -> list[str]:
    """Every distinct boxed expression in a solution, in order of appearance."""
    out: list[str] = []
    rest = solution
    while True:
        ans = last_boxed(rest)
        if ans is None:
            break
        out.append(ans)
        rest = rest[: max(rest.rfind("\\boxed"), rest.rfind("\\fbox"))]
    return list(dict.fromkeys(reversed(out)))


# --------------------------------------------------------------------------- converters


def convert_gsm8k(split: str) -> list[Problem]:
    out = []
    for i, r in enumerate(_rows(f"gsm8k/main/{split}.jsonl")):
        ans = gsm_final_answer(r["answer"])
        _require(ans is not None, f"gsm8k {split}/{i}: no '####' answer")
        out.append(
            Problem(
                id=f"gsm8k_{split}/{i}",
                source="gsm8k",
                split="train" if split == "train" else "test",
                problem=r["question"],  # verbatim: never edit problem text
                answer=ans,
                solution=r["answer"],
            )
        )
    return out


def _math_level(level: str) -> int | None:
    m = re.fullmatch(r"Level (\d)", level)
    return int(m.group(1)) if m else None  # two problems have "Level ?"


def convert_math(split: str) -> list[Problem]:
    out = []
    for subject in MATH_SUBJECTS:
        for i, r in enumerate(_rows(f"math/{subject}/{split}.jsonl")):
            ans = last_boxed(r["solution"])
            _require(ans is not None, f"math {split}/{subject}/{i}: no \\boxed answer")
            meta = {"subject": subject, "type": r["type"], "level": _math_level(r["level"])}
            # ~50 solutions box more than one distinct thing. Usually the earlier boxes
            # are intermediate values or rejected options (e.g. 4 vs the answer -4), so
            # they are NOT alternative answers; a few answers are genuinely multi-part
            # (e.g. two intersection points) and the last box is then incomplete. We keep
            # the standard last-box answer (as MATH-500 does) and just flag these.
            if len(_all_boxed(r["solution"])) > 1:
                meta["multiple_boxes"] = True
            out.append(
                Problem(
                    id=f"math_{split}/{subject}/{i}",
                    source="math",
                    split="train" if split == "train" else "test",
                    problem=r["problem"],  # verbatim: never edit problem text
                    answer=ans,
                    solution=r["solution"],
                    meta=meta,
                )
            )
    return out


def convert_math500(math_test: list[Problem]) -> list[Problem]:
    by_text = {normalize_text(p.problem): p.id for p in math_test}
    out = []
    for r in _rows("math500/default/test.jsonl"):
        uid = r["unique_id"].removesuffix(".json")  # e.g. "test/precalculus/807"
        out.append(
            Problem(
                id=f"math500/{uid.removeprefix('test/')}",
                source="math500",
                split="test",
                problem=r["problem"],  # verbatim: never edit problem text
                answer=r["answer"].strip(),
                solution=r["solution"],
                meta={
                    # same conventions as the math_* sets: snake_case subject + display type
                    "subject": uid.split("/")[1],
                    "type": r["subject"],
                    "level": int(r["level"]),
                    "unique_id": r["unique_id"],
                    "math_test_id": by_text.get(normalize_text(r["problem"])),
                },
            )
        )
    return out


def convert_gsm_symbolic(config: str) -> list[Problem]:
    out = []
    for r in _rows(f"gsm_symbolic/{config}/test.jsonl"):
        ans = gsm_final_answer(r["answer"])
        _require(ans is not None, f"gsm_symbolic {config}/{r['id']}: no '####' answer")
        out.append(
            Problem(
                id=f"gsm_symbolic_{config}/{r['id']}-{r['instance']}",
                source=f"gsm_symbolic_{config}",
                split="test",
                problem=r["question"],  # verbatim: never edit problem text
                answer=ans,
                solution=r["answer"],
                meta={
                    "template_id": r["id"],
                    "instance": r["instance"],
                    "gsm8k_test_id": f"gsm8k_test/{r['original_id']}",
                },
            )
        )
    return out


def convert_amc23() -> list[Problem]:
    return [
        Problem(
            id=f"amc23/{r['id']}",
            source="amc23",
            split="test",
            problem=r["question"],  # verbatim: never edit problem text
            answer=strip_dollars(r["answer"]),
            meta={"url": r["url"]},
        )
        for r in _rows("amc23/default/test.jsonl")
    ]


_AIME_URL = re.compile(r"(\d{4})_AIME_(I+)_Problems/Problem_(\d+)")


def convert_aime22_24() -> list[Problem]:
    out = []
    for r in _rows("aime22_24/default/train.jsonl"):
        m = _AIME_URL.search(r["url"])
        _require(m is not None, f"aime22_24/{r['id']}: unparseable url {r['url']}")
        year, exam, num = int(m.group(1)), m.group(2), int(m.group(3))
        out.append(
            Problem(
                id=f"aime22_24/{year}-{exam}-{num}",
                source="aime22_24",
                split="test",
                problem=r["problem"],  # verbatim: never edit problem text
                answer=canonical_integer(r["answer"]),  # '033' -> '33'
                solution=r["solution"],
                meta={"year": year, "exam": exam, "number": num, "url": r["url"]},
            )
        )
    return out


def convert_aime(name: str, year: int) -> list[Problem]:
    """AIME 2025/2026. The sources number problems 0-29 (aime25) and 1-30 (aime26);
    we use the 1-based position in the file for both, after checking the source ids
    are in file order. (Which 15 are exam I vs II is not recorded in the sources.)"""
    rows = _rows(f"{name}/default/test.jsonl")
    src_ids = [int(r["id"]) for r in rows]
    _require(
        src_ids in (list(range(len(rows))), list(range(1, len(rows) + 1))),
        f"{name}: source ids not sequential: {src_ids}",
    )
    return [
        Problem(
            id=f"{name}/{i}",
            source=name,
            split="test",
            problem=r["problem"],  # verbatim: never edit problem text
            answer=canonical_integer(r["answer"]),
            meta={"year": year, "position": i},
        )
        for i, r in enumerate(rows, start=1)
    ]


def convert_olympiadbench() -> list[Problem]:
    out = []
    for r in _rows("olympiadbench/default/test.jsonl"):
        _require(len(r["final_answer"]) == 1, f"olympiadbench/{r['id']}: expected 1 final_answer")
        _require(r["image_1"] is None and not r["context"], f"olympiadbench/{r['id']}: has image/context")
        # '$69$,$84$' -> '69,84'; '$\frac{1}{2}$' -> '\frac{1}{2}'
        ans = r["final_answer"][0].replace("$", "").strip()
        solution = r["solution"][0] if r["solution"] else None
        out.append(
            Problem(
                id=f"olympiadbench/{r['id']}",
                source="olympiadbench",
                split="test",
                problem=r["question"],  # verbatim: never edit problem text
                answer=ans,
                solution=solution,
                meta={
                    "answer_type": r["answer_type"],
                    "is_multiple_answer": r["is_multiple_answer"],
                    "unit": r["unit"],
                    "subfield": r["subfield"],
                    "error": r["error"],  # dataset's own tolerance note for numeric answers
                },
            )
        )
    return out


# --------------------------------------------------------------------------- pipeline


def _answer_key(ans: str) -> str:
    """Loose answer key for near-match detection only (not grading): ignores spacing,
    \\dfrac/\\tfrac spelling, and a trailing unit after a number ('3\\text{ boxes}' -> '3')."""
    a = re.sub(r"\s+|\\[!,;]|\\left|\\right", "", ans)
    a = re.sub(r"\\[dt]frac", r"\\frac", a)
    return re.sub(r"^(-?[\d.]+)\\(?:text|mbox)\{[^{}]*\}$", r"\1", a)


def _ngrams(text: str, n: int) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


class EvalIndex:
    """Eval problems indexed for decontaminating training data.

    A train problem is contaminated if its normalized text equals an eval problem's,
    or if it is a *near match*: it shares a word 13-gram with an eval problem (the
    GPT-3 contamination heuristic), is >= `threshold` similar by character-level
    SequenceMatcher ratio, AND has the same answer (up to `_answer_key`).

    This rule is deliberately conservative. On our data it flags 20 MATH train
    problems: 7 are the eval problem reformatted (LaTeX spacing, punctuation, a
    diagram setting), and 13 are MATH variants (same setup, changed numbers or
    function) whose answer happens to coincide, often a multiple-choice letter.
    Both kinds are dropped. Variants with a *different* answer are kept: MATH
    contains hundreds of them by design.
    """

    def __init__(self, evals: list[Problem], ngram: int = 13, threshold: float = 0.9):
        self.ngram, self.threshold = ngram, threshold
        self.exact = {normalize_text(p.problem) for p in evals}
        self.problems = {p.id: p for p in evals}
        self.grams: dict[str, set[str]] = defaultdict(set)
        for p in evals:
            for g in _ngrams(p.problem, ngram):
                self.grams[g].add(p.id)

    def near_match(self, p: Problem) -> str | None:
        """Id of an eval problem that `p` near-matches (see class docstring), or None."""
        candidates = set().union(*(self.grams.get(g, ()) for g in _ngrams(p.problem, self.ngram)))
        answer = _answer_key(p.answer)
        for eid in sorted(candidates):
            e = self.problems[eid]
            if _answer_key(e.answer) != answer:
                continue
            if SequenceMatcher(None, p.problem.lower(), e.problem.lower()).ratio() >= self.threshold:
                return eid
        return None


def clean_train(train: list[Problem], evals: EvalIndex) -> tuple[list[Problem], dict, dict]:
    """Drop train problems with an empty reference answer (2 MATH rows have `\\boxed{}`),
    that appear (exactly or as a near match) in an eval set, or that duplicate an
    earlier train problem. Returns (kept, drop counts, {near-match train id: eval id})."""
    kept, seen = [], set()
    dropped = Counter()
    near: dict[str, str] = {}
    for p in train:
        key = normalize_text(p.problem)
        if not p.answer:
            dropped[f"{p.source}:empty_answer"] += 1
        elif key in evals.exact:
            dropped[f"{p.source}:eval_overlap"] += 1
        elif (eid := evals.near_match(p)) is not None:
            dropped[f"{p.source}:eval_near_match"] += 1
            near[p.id] = eid
        elif key in seen:
            dropped[f"{p.source}:duplicate"] += 1
        else:
            seen.add(key)
            kept.append(p)
    return kept, dict(sorted(dropped.items())), near


def split_val(train: list[Problem], n_val: int, seed: int) -> tuple[list[Problem], list[Problem]]:
    """Seeded random hold-out of `n_val` problems; both halves keep their original order."""
    _require(0 <= n_val < len(train), f"n_val={n_val} out of range for {len(train)} problems")
    rng = random.Random(seed)
    val_ids = set(rng.sample(sorted(p.id for p in train), n_val))
    tr, va = [], []
    for p in train:
        if p.id in val_ids:
            p.split = "val"
            va.append(p)
        else:
            tr.append(p)
    return tr, va


def build(n_val_gsm8k: int, n_val_math: int, seed: int) -> tuple[dict[str, list[Problem]], dict]:
    math_test = convert_math("test")
    sets: dict[str, list[Problem]] = {
        "gsm8k_test": convert_gsm8k("test"),
        "math_test": math_test,
        "math500": convert_math500(math_test),
        "gsm_symbolic_main": convert_gsm_symbolic("main"),
        "gsm_symbolic_p1": convert_gsm_symbolic("p1"),
        "gsm_symbolic_p2": convert_gsm_symbolic("p2"),
        "amc23": convert_amc23(),
        "aime22_24": convert_aime22_24(),
        "olympiadbench": convert_olympiadbench(),
        "aime25": convert_aime("aime25", 2025),
        "aime26": convert_aime("aime26", 2026),
    }
    raw_train = {"gsm8k": convert_gsm8k("train"), "math": convert_math("train")}
    # One place for answer whitespace so no converter can miss it: LaTeX treats any
    # whitespace run as one space ('90\text{ square\nunits}' -> '90\text{ square units}').
    for p in [p for ps in (*sets.values(), *raw_train.values()) for p in ps]:
        p.answer = clean_answer(p.answer)
    evals = EvalIndex([p for ps in sets.values() for p in ps])

    gsm_train, gsm_dropped, gsm_near = clean_train(raw_train["gsm8k"], evals)
    math_train, math_dropped, math_near = clean_train(raw_train["math"], evals)
    sets["gsm8k_train"], sets["gsm8k_val"] = split_val(gsm_train, n_val_gsm8k, seed)
    sets["math_train"], sets["math_val"] = split_val(math_train, n_val_math, seed)

    _require(set(sets) == set(ALL_SETS), f"set mismatch: {set(sets) ^ set(ALL_SETS)}")
    ids = [p.id for ps in sets.values() for p in ps]
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    _require(not dupes, f"duplicate ids: {dupes[:5]}")
    for name, ps in sets.items():
        for p in ps:
            _require(bool(p.problem) and bool(p.answer), f"{name}/{p.id}: empty problem or answer")

    report = {
        "config": {"val_gsm8k": n_val_gsm8k, "val_math": n_val_math, "seed": seed},
        "train_dropped": {**gsm_dropped, **math_dropped},
        "train_eval_near_matches": {**gsm_near, **math_near},
    }
    return sets, report


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--val-gsm8k", type=int, default=250, help="GSM8K train problems held out for val")
    parser.add_argument("--val-math", type=int, default=250, help="MATH train problems held out for val")
    parser.add_argument("--seed", type=int, default=0, help="seed for the validation split")
    args = parser.parse_args(argv)

    problems = verify(RAW_DIR)
    if problems:
        print("raw data does not match its manifest; run `python -m src.data.raw` first:")
        for p in problems:
            print(f"  {p}")
        return 1

    sets, report = build(args.val_gsm8k, args.val_math, args.seed)
    files = {}
    for name in ALL_SETS:
        path = args.out / f"{name}.jsonl"
        write_problems(sets[name], path)
        files[name] = {"rows": len(sets[name]), "sha256": _sha256(path)}
        print(f"  {name:<18} {len(sets[name]):>6}")
    for k, v in report["train_dropped"].items():
        print(f"  dropped {k}: {v}")
    manifest = {**report, "files": files}
    (args.out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
