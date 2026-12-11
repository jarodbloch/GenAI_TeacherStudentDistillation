"""vLLM generation for teacher traces (CLI) and evaluation (library, used by src.evaluate).

One code path for both, so prompts, chat templates and output records are identical.

Teacher traces:
    python -m src.generate --condition long                       # all of cfg train_set
    python -m src.generate --condition long --shard 0 --num-shards 3   # split across people
    python -m src.generate --condition short --limit 20 --tag smoke    # quick test

Output: $DISTILL_OUT/traces/<condition>/<shard file>.jsonl, one line per SAMPLE:
    {id, source, answer, sample_idx, text, finish_reason, n_tokens, prompt_tokens,
     model, thinking, + grading fields from src.eval.grader.grade_record}
Resumable: re-running skips problem ids already in the file (all k samples of a
problem are written together, so a problem is either complete or absent).
Each session that adds rows appends its run_info (git sha, versions, GPU, sampling
params, chat-template hash) to <file>.gen_log.jsonl, so mixed hardware/code is visible.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from src.data.problems import Problem, load_problems
from src.eval.grader import grade_record
from src.prompts import build_messages
from src.utils import (ComputeTimer, append_jsonl, load_config, output_root, read_jsonl, repair_jsonl,
                       run_info, sha256_text, train_set_names)


def make_llm(model: str, max_tokens: int, seed: int = 0, max_model_len: int | None = None,
             gpu_memory_utilization: float = float(__import__("os").environ.get("VLLM_GPU_UTIL", "0.90"))):
    from vllm import LLM

    return LLM(
        model=model,
        dtype="bfloat16",
        seed=seed,
        max_model_len=max_model_len or max_tokens + 2048,  # prompt + generation
        gpu_memory_utilization=gpu_memory_utilization,
    )


def sampling_params(*, n: int, temperature: float, max_tokens: int, top_p: float = 1.0,
                    top_k: int = -1, stop: list[str] | None = None, seed: int | None = None):
    from vllm import SamplingParams

    kw = {"top_k": top_k} if top_k and top_k > 0 else {}  # "disabled" is -1 or 0 by vLLM version
    return SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                          stop=stop or None, seed=seed, **kw)


def run_batch(llm, problems: list[Problem], sp, *, thinking: bool, bare: bool,
              model_name: str) -> list[dict]:
    """Generate for a batch of problems; return one graded record per sample."""
    conversations = [build_messages(p.problem, p.source, bare=bare) for p in problems]
    outputs = llm.chat(
        conversations,
        sampling_params=sp,
        use_tqdm=True,
        chat_template_kwargs={"enable_thinking": thinking},  # Qwen2.5 templates ignore it
    )
    records = []
    for p, out in zip(problems, outputs):
        for j, o in enumerate(out.outputs):
            records.append({
                "id": p.id, "source": p.source, "answer": p.answer, "sample_idx": j,
                "text": o.text, "finish_reason": o.finish_reason,
                "n_tokens": len(o.token_ids), "prompt_tokens": len(out.prompt_token_ids or []),
                "model": model_name, "thinking": thinking,
                **grade_record(o.text, p, o.finish_reason),
            })
    return records


def gen_log_path(out_path) -> Path:
    out_path = Path(out_path)
    return out_path.with_name(out_path.name.removesuffix(".jsonl") + ".gen_log.jsonl")


def generate_resumable(llm, problems: list[Problem], sp, out_path, *, thinking: bool,
                       bare: bool, model_name: str, chunk_size: int) -> dict:
    """Generate in chunks, appending to out_path; skip ids already there. Returns stats."""
    repair_jsonl(out_path)
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [p for p in problems if p.id not in done]
    print(f"[generate] {len(problems)} problems, {len(done)} already done, {len(todo)} to go "
          f"-> {out_path}", flush=True)

    if todo:
        try:
            template = llm.get_tokenizer().chat_template
        except Exception:
            template = None
        append_jsonl([run_info(
            model=model_name, thinking=thinking, n_new_problems=len(todo),
            sampling={k: getattr(sp, k, None) for k in
                      ("n", "temperature", "top_p", "top_k", "max_tokens", "stop", "seed")},
            chat_template_hash=sha256_text(template),
        )], gen_log_path(out_path))

    n_tok = n_samples = n_correct = n_trunc = n_think_closed = 0
    t0 = time.time()
    for start in range(0, len(todo), chunk_size):
        chunk = todo[start : start + chunk_size]
        recs = run_batch(llm, chunk, sp, thinking=thinking, bare=bare, model_name=model_name)
        append_jsonl(recs, out_path)

        n_samples += len(recs)
        n_tok += sum(r["n_tokens"] for r in recs)
        n_correct += sum(r["correct"] for r in recs)
        n_trunc += sum(r["finish_reason"] == "length" for r in recs)
        n_think_closed += sum("</think>" in r["text"] for r in recs)
        el = time.time() - t0
        done_n = start + len(chunk)
        eta_h = el / done_n * (len(todo) - done_n) / 3600
        print(f"[generate] {done_n}/{len(todo)} problems | {n_tok / el:,.0f} tok/s | "
              f"acc {n_correct / n_samples:.3f} | trunc {n_trunc / n_samples:.3f} | "
              f"mean tok {n_tok / n_samples:,.0f} | ETA {eta_h:.2f} h", flush=True)

        if thinking and start == 0 and n_think_closed < 0.5 * n_samples:
            print("[generate] WARNING: <50% of thinking-mode outputs contain '</think>'. "
                  "Check one record: are the think tags being stripped from .text? "
                  "(filter/grading rely on them)", flush=True)
    return {"samples": n_samples, "tokens": n_tok, "seconds": time.time() - t0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, help="teacher condition in the config: long|short|small")
    ap.add_argument("--config", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems (smoke test)")
    ap.add_argument("--tag", default=None, help="suffix for the output file, e.g. 'smoke'")
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = load_config(args.config) if args.config else load_config()
    t = cfg["teachers"][args.condition]
    if not 0 <= args.shard < args.num_shards:
        ap.error("--shard must be in [0, --num-shards)")

    problems = load_problems(*train_set_names(cfg))[args.shard :: args.num_shards]
    if args.limit:
        problems = problems[: args.limit]

    name = f"shard{args.shard}of{args.num_shards}" + (f"_{args.tag}" if args.tag else "")
    out_path = output_root(cfg) / "traces" / args.condition / f"{name}.jsonl"

    sp = sampling_params(n=t["k"], temperature=t["temperature"], top_p=t.get("top_p", 1.0),
                         top_k=t.get("top_k", -1), max_tokens=cfg["max_tokens"])
    with ComputeTimer(f"gen_{args.condition}_{name}", notes=t["model"]):
        llm = make_llm(t["model"], cfg["max_tokens"], seed=args.seed)
        stats = generate_resumable(llm, problems, sp, out_path, thinking=t["thinking"],
                                   bare=False, model_name=t["model"], chunk_size=args.chunk_size)
    print(f"[generate] done: {stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
