"""Tests for src/filter_traces.py (pure core; no GPU or tokenizer needed)."""

from src.data.problems import Problem
from src.filter_traces import build_sft, clean_trace, pick, regrade


def _prob(i):
    return Problem(id=f"math_train/algebra/{i}", source="math", split="train",
                   problem=f"What is {i}+{i}?", answer=str(2 * i))


def _rec(i, s, *, correct=True, finish="stop", thinking=False, text=None):
    if text is None:
        body = f"{i}+{i}={2 * i}. Final Answer: \\boxed{{{2 * i}}}"
        text = f"<think>\nlet me think\n</think>\n\n{body}" if thinking else body
    return {"id": f"math_train/algebra/{i}", "sample_idx": s, "text": text, "correct": correct,
            "finish_reason": finish, "thinking": thinking}


PROBLEMS = {p.id: p for p in (_prob(i) for i in range(5))}


def count_chars(messages):  # stand-in tokenizer: 1 token per character
    return sum(len(m["content"]) for m in messages)


def test_clean_trace_keeps_reasoning_and_drops_tags():
    out = clean_trace("<think>\nstep 1\n</think>\n\nFinal Answer: \\boxed{4}")
    assert "<think>" not in out and "</think>" not in out
    assert out.startswith("step 1") and out.endswith("\\boxed{4}")
    assert clean_trace("no tags") == "no tags"


def test_pick_is_deterministic_and_order_independent():
    cands = [_rec(0, 0), _rec(0, 1), _rec(0, 2)]
    a = pick(cands, 0, "long", "x")
    assert pick(list(reversed(cands)), 0, "long", "x") == a
    picks = {pick(cands, seed, "long", "x")["sample_idx"] for seed in range(20)}
    assert len(picks) > 1  # different seeds can pick different samples


def test_build_sft_filters_and_intersects():
    traces = {
        "long": [
            _rec(0, 0, thinking=True), _rec(0, 1, thinking=True, correct=False),
            _rec(1, 0, thinking=True, finish="length"),                     # truncated
            _rec(2, 0, thinking=True, text="<think>never closed \\boxed{4}"),  # unclosed
            _rec(3, 0, thinking=True), _rec(4, 0, thinking=True, text="<think>" + "x" * 500 + "</think> \\boxed{8}"),  # too long
        ],
        "short": [_rec(i, 0) for i in range(5)],
        "small": [_rec(i, 0) for i in (0, 1, 3, 4)] + [_rec(2, 0, correct=False)],
    }
    traces["long"][-1]["correct"] = True
    ds, stats = build_sft(traces, PROBLEMS, count_chars, max_seq_len=300,
                          select_seed=0, bare_prompt=True)

    assert stats["intersection_problems"] == 2
    assert [r["id"] for r in ds["long"]] == [r["id"] for r in ds["short"]] == [r["id"] for r in ds["small"]]
    assert {r["id"] for r in ds["long"]} == {"math_train/algebra/0", "math_train/algebra/3"}

    s = stats["conditions"]["long"]
    assert s["samples"] == 6 and s["truncated"] == 1 and s["unclosed_think"] == 1 and s["too_long"] == 1
    assert s["final_examples"] == 2

    row = ds["long"][0]
    assert row["prompt"] == [{"role": "user", "content": "What is 0+0?"}]          # bare prompt
    assert row["completion"][0]["role"] == "assistant"
    assert "</think>" not in row["completion"][0]["content"]
    assert "let me think" in row["completion"][0]["content"]                     # reasoning kept


def test_build_sft_math_prompt_when_not_bare():
    traces = {c: [_rec(0, 0)] for c in ("long", "short", "small")}
    ds, _ = build_sft(traces, PROBLEMS, count_chars, max_seq_len=10_000,
                      select_seed=0, bare_prompt=False)
    assert ds["long"][0]["prompt"][0]["content"].startswith("Solve the following math problem.")


def test_regrade_is_report_only_by_default():
    # stored verdicts disagree with the grader: row 0 stored wrong but is right, row 1 the
    # reverse; row 2 flips too but was truncated, so it could never be kept by the filter.
    rows = [_rec(0, 0, correct=False), _rec(1, 0, correct=True, text=r"\boxed{999}"),
            _rec(2, 0, correct=True, finish="length")]
    before = [dict(r) for r in rows]
    s = regrade(rows, PROBLEMS)
    assert rows == before  # not applied: the SFT data is built from the stored verdicts
    assert s["to_correct"] == 1 and s["to_incorrect"] == 2 and s["flips_usable"] == 2
    assert s["stale_grader_version"] == 3 and s["applied"] is False


def test_regrade_apply_overwrites_verdicts():
    rows = [_rec(0, 0, correct=False)]
    s = regrade(rows, PROBLEMS, apply=True)
    assert s["applied"] is True and rows[0]["correct"] is True and rows[0]["grader_version"]


def _ds(cond, n):
    return [{"id": f"p{i:02d}", "n_tokens": 10 if cond == "long" else 1, "sample_idx": 0,
             "prompt": [], "completion": [{"role": "assistant", "content": cond}]} for i in range(n)]


def test_build_mix_ratio_and_determinism():
    from src.filter_traces import build_mix

    ds = {"long": _ds("long", 50), "short": _ds("short", 50)}
    out, s = build_mix(ds, "mix_long", {"long": 1, "short": 4}, select_seed=0)
    assert s["counts"] == {"long": 10, "short": 40} and len(out) == 50
    assert [r["id"] for r in out] == [r["id"] for r in ds["short"]]          # same problems, sorted
    assert all(r["completion"][0]["content"] == r["from_condition"] for r in out)
    again, _ = build_mix({"short": ds["short"], "long": list(reversed(ds["long"]))},
                         "mix_long", {"long": 1, "short": 4}, select_seed=0)
    assert again == out                                                       # order-independent
    other, _ = build_mix(ds, "mix_long", {"long": 1, "short": 4}, select_seed=1)
    assert other != out


def test_build_mix_rejects_mismatched_problems():
    import pytest
    from src.filter_traces import build_mix

    with pytest.raises(ValueError):
        build_mix({"long": _ds("long", 5), "short": _ds("short", 4)}, "m", {"long": 1, "short": 4}, 0)


def test_train_set_names_and_full_config():
    from src.utils import REPO_ROOT, load_config, train_set_names

    assert train_set_names({"train_set": "math_train"}) == ["math_train"]
    full = load_config(REPO_ROOT / "configs" / "full.yaml")
    assert train_set_names(full) == ["math_train", "gsm8k_train"]
    assert full["max_tokens"] == full["filter"]["max_seq_len"] == full["eval"]["max_tokens"] == 16384
    assert set(full["mix"]["mix_long"]) <= set(full["teachers"]) and set(full["mix"]["mix_large"]) <= set(full["teachers"])
