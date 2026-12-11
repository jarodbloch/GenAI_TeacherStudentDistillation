import glob
import hashlib
import json
import re

import pytest

from src.data.problems import (
    ALL_SETS,
    EVAL_SETS,
    PROCESSED_DIR,
    TRAIN_SETS,
    VAL_SETS,
    Problem,
    load_problems,
)
from src.data.process import (
    EvalIndex,
    _answer_key,
    clean_answer,
    clean_train,
    normalize_text,
    split_val,
)
from src.data.raw import DEFAULT_OUT as RAW_DIR
from src.data.raw import MATH_SUBJECTS


def test_clean_answer():
    assert clean_answer("90\\text{ square\nunits}") == "90\\text{ square units}"
    assert clean_answer(" \\left( 3, \\frac{\\pi}{2} \\right) ") == "\\left( 3, \\frac{\\pi}{2} \\right)"


# The manifest is committed to git, so its presence says nothing; look for the data itself.
needs_processed = pytest.mark.skipif(
    not all((PROCESSED_DIR / f"{name}.jsonl").exists() for name in ALL_SETS),
    reason="processed data missing (run `python -m src.data.process`)",
)


@needs_processed
def test_processed_files_match_manifest():
    """Catches stale data/processed files (e.g. code changed but processing not re-run)."""
    manifest = json.loads((PROCESSED_DIR / "manifest.json").read_text())
    assert set(manifest["files"]) == set(ALL_SETS)
    for name, entry in manifest["files"].items():
        path = PROCESSED_DIR / f"{name}.jsonl"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], name
        assert sum(1 for _ in path.open(encoding="utf-8")) == entry["rows"], name


def _p(i, text, answer="1", source="math"):
    return Problem(id=f"x/{i}", source=source, split="train", problem=text, answer=answer)


def test_clean_train_drops_overlap_duplicates_and_empty_answers():
    train = [_p(0, "A  b"), _p(1, "a b"), _p(2, "in eval"), _p(3, "fine"), _p(4, "empty", answer="")]
    kept, dropped, near = clean_train(train, EvalIndex([_p(9, "In  Eval")]))
    assert [p.id for p in kept] == ["x/0", "x/3"]
    assert dropped == {"math:duplicate": 1, "math:empty_answer": 1, "math:eval_overlap": 1}
    assert near == {}


LONG = (
    "A circle is circumscribed about an equilateral triangle with side lengths of 9 units "
    "each. What is the area of the circle, in square units? Express your answer in terms of pi."
)


@pytest.mark.parametrize(
    "a, b, same",
    [
        ("3\\text{ boxes}", "3", True),
        ("\\dfrac{1}{2}", "\\frac{1}{2}", True),
        ("\\left( 1, 2 \\right)", "(1,2)", True),
        ("\\text{(A)}", "\\text{(E)}", False),  # multiple-choice letters must stay distinct
        ("\\text{odd}", "\\text{even}", False),
        ("12", "-12", False),
    ],
)
def test_answer_key(a, b, same):
    assert (_answer_key(a) == _answer_key(b)) is same


def test_near_matches_need_same_answer():
    evals = EvalIndex([_p("e", LONG, answer="27\\pi")])
    reworded = _p(0, LONG.replace("units each.", "units  each, exactly."), answer="27 \\pi")
    variant = _p(1, LONG.replace("lengths of 9", "lengths of 6"), answer="12\\pi")  # MATH-style variant
    unrelated = _p(2, "What is 2 + 2?", answer="27\\pi")
    assert evals.near_match(reworded) == "x/e"
    assert evals.near_match(variant) is None
    assert evals.near_match(unrelated) is None
    kept, dropped, near = clean_train([reworded, variant, unrelated], evals)
    assert [p.id for p in kept] == ["x/1", "x/2"]
    assert near == {"x/0": "x/e"}


def test_split_val_is_seeded_and_disjoint():
    train = [_p(i, f"q{i}") for i in range(100)]
    tr1, va1 = split_val([Problem(**p.to_dict()) for p in train], 10, seed=0)
    tr2, va2 = split_val([Problem(**p.to_dict()) for p in train], 10, seed=0)
    assert [p.id for p in va1] == [p.id for p in va2]
    assert len(va1) == 10 and len(tr1) == 90
    assert {p.id for p in tr1}.isdisjoint(p.id for p in va1)
    assert all(p.split == "val" for p in va1)


@needs_processed
def test_processed_sets_are_disjoint_and_well_formed():
    train = load_problems(*TRAIN_SETS)
    val = load_problems(*VAL_SETS)
    evals = load_problems(*EVAL_SETS)
    assert {p.split for p in train} == {"train"}
    assert {p.split for p in val} == {"val"}
    assert {p.split for p in evals} == {"test"}

    train_text = {normalize_text(p.problem) for p in train}
    assert train_text.isdisjoint(normalize_text(p.problem) for p in val)
    assert train_text.isdisjoint(normalize_text(p.problem) for p in evals)

    ids = [p.id for name in ALL_SETS for p in load_problems(name)]
    assert len(ids) == len(set(ids))
    assert all(p.problem and p.answer for p in train + val + evals)


@needs_processed
def test_math500_is_linked_to_full_math_test():
    math_test = {p.id: p for p in load_problems("math_test")}
    for p in load_problems("math500"):
        assert math_test[p.meta["math_test_id"]].answer == p.answer


GSM_STYLE = ("gsm8k_train", "gsm8k_val", "gsm8k_test", "gsm_symbolic_main", "gsm_symbolic_p1", "gsm_symbolic_p2")
MATH_STYLE = ("math_train", "math_val", "math_test", "math500")
ID_PREFIX = {
    "gsm8k_train": "gsm8k_train", "gsm8k_val": "gsm8k_train", "gsm8k_test": "gsm8k_test",
    "math_train": "math_train", "math_val": "math_train", "math_test": "math_test",
}


# Raw file glob and question field each processed set is parsed from.
RAW_SOURCE = {
    "gsm8k_train": ("gsm8k/main/train.jsonl", "question"),
    "gsm8k_val": ("gsm8k/main/train.jsonl", "question"),
    "gsm8k_test": ("gsm8k/main/test.jsonl", "question"),
    "math_train": ("math/*/train.jsonl", "problem"),
    "math_val": ("math/*/train.jsonl", "problem"),
    "math_test": ("math/*/test.jsonl", "problem"),
    "math500": ("math500/default/test.jsonl", "problem"),
    "gsm_symbolic_main": ("gsm_symbolic/main/test.jsonl", "question"),
    "gsm_symbolic_p1": ("gsm_symbolic/p1/test.jsonl", "question"),
    "gsm_symbolic_p2": ("gsm_symbolic/p2/test.jsonl", "question"),
    "amc23": ("amc23/default/test.jsonl", "question"),
    "aime22_24": ("aime22_24/default/train.jsonl", "problem"),
    "olympiadbench": ("olympiadbench/default/test.jsonl", "question"),
    "aime25": ("aime25/default/test.jsonl", "problem"),
    "aime26": ("aime26/default/test.jsonl", "problem"),
}


def _raw_questions(name):
    pattern, field = RAW_SOURCE[name]
    out = []
    for f in sorted(glob.glob(str(RAW_DIR / pattern))):
        with open(f, encoding="utf-8") as fh:
            out.extend(json.loads(line)[field] for line in fh)
    return out


@needs_processed
@pytest.mark.parametrize("name", ALL_SETS)
def test_problem_text_is_verbatim_source(name):
    """Problem text is never edited: it is byte-identical to the source question."""
    assert set(RAW_SOURCE) == set(ALL_SETS)
    processed = [p.problem for p in load_problems(name)]
    raw = _raw_questions(name)
    if name in EVAL_SETS:
        assert sorted(processed) == sorted(raw)  # same multiset: nothing dropped or edited
    else:
        raw_set = set(raw)  # train/val: a cleaned subset of the source
        assert all(q in raw_set for q in processed)


@needs_processed
@pytest.mark.parametrize("name", ALL_SETS)
def test_every_record_follows_unified_format(name):
    """The conventions documented in src/data/problems.py hold for every record."""
    for p in load_problems(name):
        assert p.problem.strip(), p.id
        assert p.answer == clean_answer(p.answer) and p.answer, p.id
        assert "\\boxed" not in p.answer and not (p.answer.startswith("$") and p.answer.endswith("$")), p.id
        assert p.id.split("/")[0] == ID_PREFIX.get(name, name), p.id
        if name in GSM_STYLE:
            assert re.fullmatch(r"-?(0|[1-9]\d*)(\.\d*[1-9])?", p.answer), (p.id, p.answer)
            assert "\n#### " in p.solution, p.id
        if name in MATH_STYLE:
            assert p.meta["subject"] in MATH_SUBJECTS, p.id
            assert p.meta["level"] in (1, 2, 3, 4, 5, None), p.id
        if name.startswith("aime"):
            assert re.fullmatch(r"0|[1-9]\d{0,2}", p.answer), (p.id, p.answer)
            assert p.meta["year"] in (2022, 2023, 2024, 2025, 2026), p.id
