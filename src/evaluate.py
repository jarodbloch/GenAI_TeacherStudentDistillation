"""Evaluate one model on the eval sets: greedy generation + grading.

    python -m src.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --name 0.5b_zeroshot
    python -m src.evaluate --model $DISTILL_OUT/ckpts/0.5b_long_seed0 --name 0.5b_long_seed0
    python -m src.evaluate --model UWNSL/Qwen2.5-0.5B-Instruct_Long_CoT --name ref_0.5b_long
    python -m src.evaluate ... --limit 20          # smoke test
    python -m src.evaluate --name 0.5b_long_seed0 --regrade   # no GPU: re-grade stored outputs

Settings follow Li et al.: greedy, chat template, MATH_PROMPT for MATH-style sets and the
bare question for GSM-style sets, stop strings "Problem:" / "Q:", max_tokens from the config.

Per-sample outputs (large): $DISTILL_OUT/eval/<name>/<set>.jsonl  (resumable)
  + <set>.gen_log.jsonl: one run_info row per generation session (GPU, versions, git sha)
Metrics (small, COMMIT THESE): results/<name>/<set>.json

--regrade re-grades the stored outputs with the current src.eval.grader and rewrites both
files. Use it after any grader change (GRADER_VERSION bump) instead of regenerating.
Without --regrade, stored grades are never rewritten: if a set's outputs were graded by a
different grader version (e.g. generated before a grader change), its metrics are NOT
computed (they would mix graders) and the command exits non-zero, asking for --regrade.

GSM-Symbolic robustness (Mirzadeh et al.): each gsm_symbolic_* set has 50 instances per
template, built from a subset of GSM8K test questions (meta.gsm8k_test_id). We store
per-instance accuracies (mean +- std over the 50 instance sets) for gsm_symbolic_*, and for
gsm8k_test the accuracy on exactly the questions each symbolic set was built from, so the
reported drop compares like with like.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.data.problems import Problem, load_problems
from src.eval.grader import GRADER_VERSION, grade_record
from src.generate import gen_log_path, generate_resumable, make_llm, sampling_params
from src.prompts import eval_stop, is_gsm
from src.utils import (ComputeTimer, load_config, output_root, read_jsonl, run_info, write_json,
                       write_jsonl)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SYMBOLIC_SETS = ("gsm_symbolic_main", "gsm_symbolic_p1", "gsm_symbolic_p2")


def _acc(rows: list[dict], key: str = "correct") -> float:
    return round(sum(bool(r.get(key)) for r in rows) / len(rows), 4) if rows else 0.0


def metrics(rows: list[dict]) -> dict:
    """Accuracy, outcome breakdown and length statistics for one set."""
    n = len(rows)
    toks = [r["n_tokens"] for r in rows]
    toks_ok = [r["n_tokens"] for r in rows if r["correct"]]
    m = {
        "n": n,
        "acc": _acc(rows),
        # why non-correct answers failed: mismatch / no_box / no_number / truncated / timeout
        "reason_counts": dict(Counter(r["reason"] for r in rows)),
        "outcome_counts": dict(Counter(r["outcome"] for r in rows)),
        "method_counts": dict(Counter(r["method"] for r in rows if r["method"])),
        "mean_tokens": round(statistics.mean(toks), 1) if toks else 0.0,
        "median_tokens": statistics.median(toks) if toks else 0,
        "mean_tokens_correct": round(statistics.mean(toks_ok), 1) if toks_ok else None,
        "trunc_rate": round(sum(r["finish_reason"] == "length" for r in rows) / n, 4) if n else 0.0,
        "boxed_rate": round(sum(r.get("n_boxes", 0) > 0 for r in rows) / n, 4) if n else 0.0,
    }
    if rows and is_gsm(rows[0]["source"]):
        m["acc_boxed"] = _acc(rows, "correct_boxed")
        m["acc_last_number"] = _acc(rows, "correct_last_number")
    return m


def symbolic_metrics(rows: list[dict], problems: dict[str, Problem]) -> dict:
    """Per-instance accuracy for a GSM-Symbolic set (each instance covers every template)."""
    by_inst: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_inst[problems[r["id"]].meta["instance"]].append(r)
    accs = [_acc(by_inst[i]) for i in sorted(by_inst)]
    return {
        "n_instances": len(accs),
        "n_templates": len({problems[r["id"]].meta["template_id"] for r in rows}),
        "instance_accs": accs,
        "instance_mean": round(statistics.mean(accs), 4) if accs else None,
        "instance_std": round(statistics.stdev(accs), 4) if len(accs) > 1 else None,
    }


def matched_gsm8k_metrics(rows: list[dict]) -> dict:
    """GSM8K accuracy on exactly the questions each GSM-Symbolic set was built from."""
    out = {}
    for s in SYMBOLIC_SETS:
        try:
            ids = {p.meta["gsm8k_test_id"] for p in load_problems(s)}
        except FileNotFoundError:
            continue
        sub = [r for r in rows if r["id"] in ids]
        out[s] = {"n": len(sub), "acc": _acc(sub), "acc_boxed": _acc(sub, "correct_boxed"),
                  "acc_last_number": _acc(sub, "correct_last_number")}
    return out


def stale_rows(rows: list[dict]) -> int:
    """Rows not graded by the current grader version (None = pre-versioning grader)."""
    return sum(r.get("grader_version") != GRADER_VERSION for r in rows)


def regrade_rows(rows: list[dict], problems: dict[str, Problem]) -> int:
    """Overwrite grading fields with the current grader; return how many `correct` flipped."""
    flipped = 0
    for r in rows:
        new = grade_record(r["text"], problems[r["id"]], r["finish_reason"])
        flipped += bool(r.get("correct")) != new["correct"]
        r.update(new)
    return flipped


def set_metrics(s: str, rows: list[dict], problems: dict[str, Problem]) -> dict:
    m = {"set": s, **metrics(rows)}
    if s in SYMBOLIC_SETS:
        m["symbolic"] = symbolic_metrics(rows, problems)
    if s == "gsm8k_test":
        m["matched_to_symbolic"] = matched_gsm8k_metrics(rows)
    return m


def _mixed(sessions: list[dict], key: str) -> set:
    vals = set()
    for x in sessions:
        v = x.get(key)
        vals.add(repr(v) if isinstance(v, dict) else v)
    return vals


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="HF id or local checkpoint dir (not needed with --regrade)")
    ap.add_argument("--name", required=True, help="run name, e.g. 0.5b_long_seed0")
    ap.add_argument("--sets", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--chunk-size", type=int, default=2048)
    ap.add_argument("--regrade", action="store_true", help="re-grade stored outputs; no generation")
    args = ap.parse_args(argv)
    if not args.regrade and not args.model:
        ap.error("--model is required unless --regrade")
    cfg = load_config(args.config) if args.config else load_config()
    sets = args.sets or cfg["eval"]["sets"]
    max_tokens = cfg["eval"]["max_tokens"]
    suffix = f"_limit{args.limit}" if args.limit else ""
    eval_dir = output_root(cfg) / "eval" / args.name

    job = f"{'regrade' if args.regrade else 'eval'}_{args.name}{suffix}"
    n_errors = 0
    with ComputeTimer(job, notes=",".join(sets)) as timer:
        llm = None
        for s in sets:
            problems = load_problems(s)[: args.limit] if args.limit else load_problems(s)
            by_id = {p.id: p for p in problems}
            out = eval_dir / f"{s}{suffix}.jsonl"
            if args.regrade:
                if not out.exists():
                    print(f"[evaluate] {s}: no stored outputs at {out}; skipped", flush=True)
                    continue
            elif by_id.keys() <= {r["id"] for r in read_jsonl(out)}:
                print(f"[evaluate] {s}: all {len(by_id)} outputs already generated", flush=True)
            else:  # load the model only if some set still needs generating (cheap no-op chunks)
                llm = llm or make_llm(args.model, max_tokens)
                sp = sampling_params(n=1, temperature=0.0, max_tokens=max_tokens,
                                     stop=eval_stop(problems[0].source))
                generate_resumable(llm, problems, sp, out, thinking=False, bare=False,
                                   model_name=args.model, chunk_size=args.chunk_size)

            rows = [r for r in read_jsonl(out) if r["id"] in by_id]
            flipped = None
            if args.regrade:
                flipped = regrade_rows(rows, by_id)
                write_jsonl(rows, out)
            elif (n_stale := stale_rows(rows)):
                print(f"[evaluate] ERROR {s}: {n_stale}/{len(rows)} stored outputs were graded by a "
                      f"different grader version than {GRADER_VERSION}; metrics NOT written. Run "
                      f"`python -m src.evaluate --name {args.name} --sets {s}"
                      f"{f' --limit {args.limit}' if args.limit else ''} --regrade`", flush=True)
                n_errors += 1
                continue
            sessions = read_jsonl(gen_log_path(out))
            warns = [f"outputs generated with different {key} across sessions: {sorted(map(str, vals))}"
                     for key in ("gpu", "git_sha", "versions", "chat_template_hash")
                     if len(vals := _mixed(sessions, key)) > 1]
            for w in warns:
                print(f"[evaluate] WARNING {s}: {w}", flush=True)
            m = {
                **set_metrics(s, rows, by_id),
                "complete": len(rows) == len(problems),
                "model": args.model or (rows[0]["model"] if rows else None),
                "name": args.name, "max_tokens": max_tokens,
                "regrade_flipped": flipped,
                "graded_with": run_info(),          # code + grader that produced these numbers
                "generation_sessions": sessions,    # who/where/what generated the outputs
                "comparability_warnings": warns,
            }
            write_json(m, RESULTS_DIR / args.name / f"{s}{suffix}.json")
            extra = (f" boxed={m['acc_boxed']} last_num={m['acc_last_number']}" if "acc_boxed" in m else "")
            print(f"[evaluate] {args.name} {s}: acc={m['acc']}{extra} n={m['n']} "
                  f"median_tok={m['median_tokens']} trunc={m['trunc_rate']} "
                  f"reasons={m['reason_counts']} flipped={flipped}", flush=True)
    print(f"[evaluate] total {timer.seconds / 60:.1f} min")
    return 1 if n_errors else 0


if __name__ == "__main__":
    sys.exit(main())
