"""Tests for the eval/aggregation logic (no GPU): src.evaluate metrics and src.results parsing."""

import pytest

from src.data.problems import Problem
from src.eval.grader import GRADER_VERSION
from src.evaluate import metrics, regrade_rows, stale_rows, symbolic_metrics
from src.results import parse_run


def _row(pid, correct, n_tokens=10, finish="stop", source="gsm_symbolic", reason=None):
    return {"id": pid, "source": source, "correct": correct, "n_tokens": n_tokens,
            "finish_reason": finish, "outcome": "correct" if correct else "incorrect",
            "reason": reason or ("match" if correct else "mismatch"),
            "method": "numeric" if correct else None, "n_boxes": 0,
            "correct_boxed": False, "correct_last_number": correct}


def test_metrics_lengths_and_reasons():
    rows = [_row("a", True, 10), _row("b", False, 30), _row("c", False, 100, "length", reason="truncated")]
    m = metrics(rows)
    assert m["acc"] == round(1 / 3, 4)
    assert m["median_tokens"] == 30 and m["mean_tokens_correct"] == 10
    assert m["trunc_rate"] == round(1 / 3, 4)
    assert m["reason_counts"] == {"match": 1, "mismatch": 1, "truncated": 1}
    assert m["acc_boxed"] == 0.0 and m["acc_last_number"] == m["acc"]


def test_symbolic_metrics_per_instance():
    probs, rows = {}, []
    for inst in range(3):
        for t in range(2):
            pid = f"gsm_symbolic_main/{t}-{inst}"
            probs[pid] = Problem(id=pid, source="gsm_symbolic", split="test", problem="q", answer="1",
                                 meta={"instance": inst, "template_id": t, "gsm8k_test_id": f"gsm8k_test/{t}"})
            rows.append(_row(pid, correct=(inst == 0 or t == 0)))
    s = symbolic_metrics(rows, probs)
    assert s["n_instances"] == 3 and s["n_templates"] == 2
    assert s["instance_accs"] == [1.0, 0.5, 0.5]
    assert s["instance_mean"] == round(2 / 3, 4) and s["instance_std"] > 0


def test_regrade_rows_overwrites_stale_fields():
    p = Problem(id="math/1", source="math", split="test", problem="q", answer="4")
    rows = [{"id": "math/1", "text": r"\boxed{4}", "finish_reason": "stop", "correct": False}]
    assert regrade_rows(rows, {"math/1": p}) == 1
    assert rows[0]["correct"] is True and rows[0]["grader_version"]


def test_stale_rows_counts_other_grader_versions():
    rows = [{"grader_version": GRADER_VERSION}, {"grader_version": "0.9"}, {}]  # {} = pre-versioning
    assert stale_rows(rows) == 2
    assert stale_rows(rows[:1]) == 0


@pytest.mark.parametrize(
    "name, key",
    [
        ("0.5b_long_seed0", ("0.5b", "sft", "long")),
        ("1.5b_short_seed2", ("1.5b", "sft", "short")),
        ("0.5b_mix_long_seed1", ("0.5b", "sft", "mix_long")),
        ("0.5b_mix_large_seed1", ("0.5b", "sft", "mix_large")),
        ("0.5b_kd_long_seed0", ("0.5b", "kd", "long")),
        ("0.5b_gkd-l0.5-b0.9_small_seed0", ("0.5b", "gkd-l0.5-b0.9", "small")),
        ("0.5b_gkd-l1-b0.5_mix_long_seed0", ("0.5b", "gkd-l1-b0.5", "mix_long")),
        ("0.5b_zeroshot", ("0.5b", "", "zeroshot")),
        ("ref_0.5b_long", ("ref_0.5b_long", "", "reference")),
        ("0.5b_bad_tag_long_seed0", ("0.5b_bad_tag_long_seed0", "", "other")),  # method has '_'
        ("whatever", ("whatever", "", "other")),
    ],
)
def test_parse_run(name, key):
    assert parse_run(name) == key
