"""Turn raw teacher traces into the SFT datasets (one per condition).

    python -m src.filter_traces            # reads $DISTILL_OUT/traces/*, writes $DISTILL_OUT/sft/*
    python -m src.filter_traces --regrade  # same, but filter on the CURRENT grader's verdicts

Steps (per condition):
  1. Merge shard files (shard*of*.jsonl; tagged files like *_smoke.jsonl are ignored).
     Every sample is also re-graded with the current src.eval.grader (cheap; text only).
     By default this is REPORT-ONLY: filtering uses the `correct` stored at generation
     time, so re-running reproduces the SFT data every existing seed was trained on, and
     stats.json `regrade_check` says how many verdicts the current grader would flip.
     `--regrade` filters on the new verdicts instead. That can change the training data:
     only do it between experiments, never between seeds of one experiment.
  2. Keep samples that are correct, finished (finish_reason == "stop") and, for thinking
     mode, closed their </think>.
  3. Clean: drop the <think>/</think> tags, KEEP the reasoning text (Li et al.'s QwQ
     traces have no tags; reasoning flows into the answer).
  4. Drop samples whose prompt+completion exceeds filter.max_seq_len student tokens.
     (Li et al. truncate at cutoff_len; truncation cuts off the final answer, so we drop
     and report how many.)
Then across conditions:
  5. Keep only problems that have >=1 surviving sample in EVERY condition.
  6. Pick 1 sample per problem per condition, by a hash of (select_seed, condition, id):
     deterministic and order-independent, so every teammate gets byte-identical files.
  7. Mix Distillation (Li et al. 2025), if the config has `mix`: e.g. mix_long {long: 1,
     short: 4} takes the long trace for a deterministic 1/5 of the shared problems and the
     short trace for the rest, so every dataset has the same problems and size.
Writes sft/<condition>.jsonl (and sft/<mix name>.jsonl) (TRL conversational prompt-completion format) and
sft/stats.json (teacher accuracy, truncation, drop counts, lengths, sha256s).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from src.data.problems import load_problems
from src.eval.grader import GRADER_VERSION, grade_record
from src.prompts import build_messages
from src.utils import load_config, output_root, read_jsonl, train_set_names, write_json, write_jsonl

SHARD_RE = re.compile(r"^shard\d+of\d+\.jsonl$")


def clean_trace(text: str) -> str:
    """Remove think tags, keep their content; collapse the blank lines they leave."""
    text = text.replace("<think>", "").replace("</think>", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_condition(trace_dir: Path) -> list[dict]:
    files = sorted(f for f in trace_dir.glob("*.jsonl") if SHARD_RE.match(f.name))
    if not files:
        raise FileNotFoundError(f"no shard*of*.jsonl files in {trace_dir}")
    rows, seen = [], set()
    for f in files:
        for r in read_jsonl(f):
            key = (r["id"], r["sample_idx"])
            if key in seen:  # same shard generated twice (e.g. by two people)
                continue
            seen.add(key)
            rows.append(r)
    return rows


def regrade(rows: list[dict], problems: dict, *, apply: bool = False) -> dict:
    """Grade every row with the current grader and count how its verdict differs from the
    stored `correct`. Rows are only modified when `apply` is True.

    `flips_usable` counts flips among finished samples with a closed </think> (or no
    thinking): the only ones the filter can keep, so the only flips that can change the
    SFT data."""
    s = {"rows": len(rows), "applied": apply, "stale_grader_version": 0,
         "to_correct": 0, "to_incorrect": 0, "flips_usable": 0}
    for r in rows:
        s["stale_grader_version"] += r.get("grader_version") != GRADER_VERSION
        new = grade_record(r["text"], problems[r["id"]], r["finish_reason"])
        old = bool(r.get("correct"))
        if old != new["correct"]:
            s["to_correct" if new["correct"] else "to_incorrect"] += 1
            usable = r["finish_reason"] == "stop" and (not r.get("thinking") or "</think>" in r["text"])
            s["flips_usable"] += usable
        if apply:
            r.update(new)
    return s


def pick(candidates: list[dict], seed: int, condition: str, pid: str) -> dict:
    h = hashlib.sha256(f"{seed}|{condition}|{pid}".encode()).hexdigest()
    candidates = sorted(candidates, key=lambda r: r["sample_idx"])
    return random.Random(int(h[:16], 16)).choice(candidates)


def build_sft(
    traces: dict[str, list[dict]],
    problems: dict[str, object],
    count_tokens: Callable[[list[dict]], int],
    *,
    max_seq_len: int,
    select_seed: int,
    bare_prompt: bool,
) -> tuple[dict[str, list[dict]], dict]:
    """Pure core (testable without GPUs/tokenizers). Returns (datasets, stats)."""
    stats: dict = {"conditions": {}}
    survivors: dict[str, dict[str, list[dict]]] = {}

    for cond, rows in traces.items():
        s = {"samples": len(rows), "problems_attempted": len({r["id"] for r in rows}),
             "correct": 0, "truncated": 0, "unclosed_think": 0, "too_long": 0}
        by_id: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            s["truncated"] += r["finish_reason"] == "length"
            if not r["correct"]:
                continue
            s["correct"] += 1
            if r["finish_reason"] != "stop":
                continue
            if r.get("thinking") and "</think>" not in r["text"]:
                s["unclosed_think"] += 1
                continue
            p = problems[r["id"]]
            prompt = build_messages(p.problem, p.source, bare=bare_prompt)
            completion = [{"role": "assistant", "content": clean_trace(r["text"])}]
            n_tok = count_tokens(prompt + completion)
            if n_tok > max_seq_len:
                s["too_long"] += 1
                continue
            by_id[r["id"]].append({**r, "_prompt": prompt, "_completion": completion, "_ntok": n_tok})
        s["teacher_sample_acc"] = round(s["correct"] / max(s["samples"], 1), 4)
        s["trunc_rate"] = round(s["truncated"] / max(s["samples"], 1), 4)
        s["problems_with_usable_trace"] = len(by_id)
        survivors[cond] = by_id
        stats["conditions"][cond] = s

    common = sorted(set.intersection(*(set(v) for v in survivors.values())))
    stats["intersection_problems"] = len(common)

    datasets = {}
    for cond, by_id in survivors.items():
        out = []
        for pid in common:
            r = pick(by_id[pid], select_seed, cond, pid)
            out.append({"id": pid, "prompt": r["_prompt"], "completion": r["_completion"],
                        "n_tokens": r["_ntok"], "sample_idx": r["sample_idx"]})
        lens = [r["n_tokens"] for r in out]
        stats["conditions"][cond].update({
            "final_examples": len(out),
            "mean_tokens": round(statistics.mean(lens), 1) if lens else 0,
            "median_tokens": statistics.median(lens) if lens else 0,
            "max_tokens": max(lens) if lens else 0,
        })
        datasets[cond] = out
    return datasets, stats


def build_mix(datasets: dict[str, list[dict]], name: str, ratio: dict[str, int],
              select_seed: int) -> tuple[list[dict], dict]:
    """Mix two conditions' datasets over their shared problems in the given ratio.

    Problems are ordered by a hash of (select_seed, name, id); the first
    round(n * ra / (ra + rb)) take condition a's trace, the rest condition b's. Output is
    sorted by id like the single-condition files; each row records `from_condition`."""
    if len(ratio) != 2:
        raise ValueError(f"mix {name}: expected two conditions, got {ratio}")
    (a, ra), (b, rb) = ratio.items()
    by_id = {c: {r["id"]: r for r in datasets[c]} for c in (a, b)}
    if set(by_id[a]) != set(by_id[b]):
        raise ValueError(f"mix {name}: {a} and {b} cover different problems")
    ids = sorted(by_id[a], key=lambda pid: hashlib.sha256(f"{select_seed}|{name}|{pid}".encode()).hexdigest())
    n_a = round(len(ids) * ra / (ra + rb))
    take_a = set(ids[:n_a])
    out = [{**by_id[a if pid in take_a else b][pid], "from_condition": a if pid in take_a else b}
           for pid in sorted(ids)]
    lens = [r["n_tokens"] for r in out]
    stats = {"ratio": dict(ratio), "counts": {a: n_a, b: len(ids) - n_a}, "final_examples": len(out),
             "mean_tokens": round(statistics.mean(lens), 1) if lens else 0,
             "median_tokens": statistics.median(lens) if lens else 0}
    return out, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--regrade", action="store_true",
                    help="filter on the current grader's verdicts (may change the SFT data)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config) if args.config else load_config()

    from transformers import AutoTokenizer

    # Both students share the Qwen2.5 tokenizer; count with the student's template.
    tok = AutoTokenizer.from_pretrained(next(iter(cfg["students"].values())))

    def count_tokens(messages: list[dict]) -> int:
        # tokenize=False + explicit encode: apply_chat_template(tokenize=True) returns a dict
        # in newer transformers, and len(dict) would silently be 2.
        text = tok.apply_chat_template(messages, tokenize=False)
        return len(tok(text, add_special_tokens=False)["input_ids"])

    root = output_root(cfg)
    traces = {c: load_condition(root / "traces" / c) for c in cfg["teachers"]}
    problems = {p.id: p for p in load_problems(*train_set_names(cfg))}
    regrade_stats = {}
    for cond, rows in traces.items():
        regrade_stats[cond] = regrade(rows, problems, apply=args.regrade)
        print(f"[filter] regrade {'APPLIED' if args.regrade else 'check (not applied)'} "
              f"{cond}: {regrade_stats[cond]}", flush=True)
    if not args.regrade and any(s["flips_usable"] for s in regrade_stats.values()):
        print("[filter] NOTE: the current grader disagrees with the stored verdicts on some usable "
              "samples (see flips_usable). The SFT data below uses the STORED verdicts, unchanged.",
              flush=True)
    datasets, stats = build_sft(
        traces, problems, count_tokens,
        max_seq_len=cfg["filter"]["max_seq_len"],
        select_seed=cfg["filter"]["select_seed"],
        bare_prompt=cfg["sft"]["sft_prompt_bare"],
    )
    # Which grader the kept/dropped decisions came from: the current one with --regrade,
    # otherwise whatever graded each sample at generation time (None = pre-versioning grader).
    stats["filtered_with"] = (
        {"grader_version": GRADER_VERSION} if args.regrade else
        {"stored_grader_versions": dict(Counter(str(r.get("grader_version")) for rows in traces.values()
                                                for r in rows))}
    )
    stats["regrade_check"] = regrade_stats
    stats["mix"] = {}
    for name, ratio in (cfg.get("mix") or {}).items():
        datasets[name], stats["mix"][name] = build_mix(datasets, name, ratio, cfg["filter"]["select_seed"])
    stats["by_source"] = {c: dict(Counter(r["id"].split("/")[0] for r in rows)) for c, rows in datasets.items()}
    stats["sha256"] = {}
    for cond, rows in datasets.items():
        path = root / "sft" / f"{cond}.jsonl"
        write_jsonl(rows, path)
        stats["sha256"][cond] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(stats, root / "sft" / "stats.json")
    # small copy in the repo so teammates can diff (and it goes in the report)
    write_json(stats, Path(__file__).resolve().parents[1] / "results" / "sft_data_stats.json")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
