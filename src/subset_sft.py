"""Reduced-scale SFT data: the SAME n problems from every condition's file (for small GPUs).

    python -m src.subset_sft --n 2000                      # -> $DISTILL_OUT/sft_sub2000/<cond>.jsonl
    python -m src.subset_sft --n 2000 --max-tokens 8000    # also skip problems with a longer trace

Problems are drawn deterministically (sha256 of "<seed>|<id>") from those present in every
condition file, so all conditions train on identical problems and only the teacher differs.
--max-tokens drops a problem from ALL conditions if any condition's completion is longer
(keeps the subset identical; biases slightly toward shorter, easier problems).
Rows are copied verbatim. Writes stats.json next to the subsets.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from src.utils import load_config, output_root, read_jsonl, write_json, write_jsonl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conds", nargs="+", default=["long", "short", "small", "mix_long", "mix_large"])
    ap.add_argument("--out", default=None, help="default: $DISTILL_OUT/sft_sub<n>")
    args = ap.parse_args(argv)
    root = output_root(load_config())
    data = {c: {r["id"]: r for r in read_jsonl(root / "sft" / f"{c}.jsonl")} for c in args.conds}
    for c, rows in data.items():
        if not rows:
            raise FileNotFoundError(root / "sft" / f"{c}.jsonl")
    ids = set.intersection(*(set(d) for d in data.values()))
    dropped_long = 0
    if args.max_tokens:
        keep = {i for i in ids if max(data[c][i]["n_tokens"] for c in data) <= args.max_tokens}
        dropped_long = len(ids) - len(keep)
        ids = keep
    order = sorted(ids, key=lambda i: hashlib.sha256(f"{args.seed}|{i}".encode()).hexdigest())
    chosen = order[: args.n]
    if len(chosen) < args.n:
        print(f"[subset] only {len(chosen)} problems available (< {args.n})", file=sys.stderr)
    out = Path(args.out) if args.out else root / f"sft_sub{args.n}"
    stats = {"n": len(chosen), "seed": args.seed, "max_tokens": args.max_tokens,
             "pool": len(ids) + dropped_long, "dropped_too_long": dropped_long,
             "by_source": {}, "conditions": {}}
    for c in args.conds:
        rows = [data[c][i] for i in chosen]
        write_jsonl(rows, out / f"{c}.jsonl")
        toks = sorted(r["n_tokens"] for r in rows)
        stats["conditions"][c] = {"examples": len(rows), "total_tokens": sum(toks),
                                  "mean_tokens": round(sum(toks) / len(toks), 1),
                                  "median_tokens": toks[len(toks) // 2], "max_tokens": toks[-1]}
    for i in chosen:
        src = i.split("/")[0]
        stats["by_source"][src] = stats["by_source"].get(src, 0) + 1
    write_json(stats, out / "stats.json")
    for c, st in stats["conditions"].items():
        print(f"[subset] {c}: {st}")
    print(f"[subset] {len(chosen)} problems {stats['by_source']} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
