"""Aggregate results/<run>/<set>.json into report tables, deltas and a plot.

    python -m src.results          # writes results/report_tables.md, results/acc_vs_tokens.png

Run names (src.evaluate --name):
    <student>_zeroshot                     e.g. 0.5b_zeroshot
    ref_<anything>                         Li et al.'s released checkpoints (harness check)
    <student>_<cond>_seed<k>               e.g. 0.5b_long_seed0
      cond = [<method>_]<data>
        data   long | short | small | mix_long | mix_large      (short == large teacher)
        method omitted for plain SFT; otherwise a tag WITHOUT underscores, e.g.
               kd_long, gkd-l0.5-b0.9_long, gkd-l1-b0.5_mix_long
Anything else is listed under "other". Seeds are combined (mean +- std over seeds).
Deltas are computed per (student, method): ΔLong = long - short, ΔLarge = short - small.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from src.data.problems import EVAL_SETS
from src.eval.grader import GRADER_VERSION

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SEED_RE = re.compile(r"^(?P<student>[\d.]+b)_(?P<cond>.+)_seed(?P<seed>\d+)$")
DATA_CONDS = ("mix_long", "mix_large", "long", "short", "small")  # longest suffix first
DATA_LABEL = {"long": "Long CoT", "short": "Short CoT = Large", "small": "Small teacher",
              "mix_long": "Mix-Long", "mix_large": "Mix-Large"}
SYMBOLIC_SETS = ("gsm_symbolic_main", "gsm_symbolic_p1", "gsm_symbolic_p2")
# canonical column order: main, hard, post-cutoff (anything else in EVAL_SETS after these)
_ORDER = ["math500", "gsm8k_test", "math_test", "amc23", "aime22_24", "olympiadbench", "aime25", "aime26"]
MAIN_SETS = _ORDER + [s for s in EVAL_SETS if s not in SYMBOLIC_SETS and s not in _ORDER]
LENGTH_SETS = ("math500", "gsm8k_test")
SET_LABEL = {"math500": "MATH-500", "math_test": "MATH", "gsm8k_test": "GSM8K", "amc23": "AMC23",
             "aime22_24": "AIME22-24", "olympiadbench": "OlyBench", "aime25": "AIME25",
             "aime26": "AIME26", "gsm_symbolic_main": "Sym", "gsm_symbolic_p1": "Sym-P1",
             "gsm_symbolic_p2": "Sym-P2"}


def parse_run(name: str) -> tuple:
    """Run name -> row key (student, method, data). data in DATA_CONDS, or
    'zeroshot' / 'reference' / 'other' (then method is '')."""
    if (m := SEED_RE.match(name)):
        cond = m["cond"]
        for d in DATA_CONDS:
            if cond == d:
                return (m["student"], "sft", d)
            if cond.endswith("_" + d) and "_" not in cond[: -len(d) - 1]:
                return (m["student"], cond[: -len(d) - 1], d)
        return (name, "", "other")
    if name.endswith("_zeroshot"):
        return (name.removesuffix("_zeroshot"), "", "zeroshot")
    if name.startswith("ref_"):
        return (name, "", "reference")
    return (name, "", "other")


def load_runs() -> dict:
    """{(student, method, data): {set: [metrics per seed]}}"""
    runs: dict = defaultdict(lambda: defaultdict(list))
    for f in sorted(RESULTS_DIR.glob("*/*.json")):
        if f.parent.name == "train" or "_limit" in f.stem:
            continue
        m = json.loads(f.read_text())
        m["_run"] = f.parent.name
        runs[parse_run(f.parent.name)][f.stem].append(m)
    return runs


def _sort_key(k: tuple):
    order = {"zeroshot": 0, "long": 1, "short": 2, "small": 3, "mix_long": 4, "mix_large": 5,
             "reference": 6, "other": 7}
    return (k[0], k[1] != "sft", k[1], order[k[2]])


def _label(k: tuple) -> str:
    student, method, data = k
    if data in ("zeroshot", "reference", "other"):
        return {"zeroshot": f"{student} | zero-shot", "reference": f"{student} | Li et al. ckpt",
                "other": f"{student} | other"}[data]
    return f"{student} | {method} | {DATA_LABEL[data]}"


def pct(vals: list[float]) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{100 * vals[0]:.1f}"
    return f"{100 * statistics.mean(vals):.1f} ± {100 * statistics.stdev(vals):.1f}"


def _mean(vals) -> float | None:
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def _tok(v: float | None) -> str:
    """Token count cell; '-' when the field is missing (results from before it was recorded)."""
    return "-" if v is None else f"{v:,.0f}"


def _grader_version(m: dict) -> str | None:
    return (m.get("graded_with") or {}).get("grader_version")


def stale_warnings(runs: dict) -> list[str]:
    """Numbers graded by an older grader, or seeds that are not comparable with each other."""
    out = []
    for key, per_set in runs.items():
        for s, ms in per_set.items():
            for m in ms:
                if _grader_version(m) != GRADER_VERSION:
                    out.append(f"{m['_run']}/{s}: grader {_grader_version(m)} != current "
                               f"{GRADER_VERSION} (run `python -m src.evaluate --name {m['_run']} --regrade`)")
                for w in m.get("comparability_warnings", []):
                    out.append(f"{m['_run']}/{s}: {w}")
                if m.get("complete") is False:
                    out.append(f"{m['_run']}/{s}: incomplete ({m['n']} rows); resume the eval")
            if len({m.get("max_tokens") for m in ms}) > 1:
                out.append(f"{_label(key)} {s}: seeds used different max_tokens")
    return out


def accuracy_table(runs: dict, sets: list[str]) -> list[str]:
    lines = ["| Student \\| method \\| data | " + " | ".join(SET_LABEL.get(s, s) for s in sets) + " | seeds |",
             "|---" * (len(sets) + 2) + "|"]
    for k in sorted(runs, key=_sort_key):
        per_set = runs[k]
        seeds = max(len(v) for v in per_set.values())
        lines.append(f"| {_label(k)} | " + " | ".join(pct([m["acc"] for m in per_set.get(s, [])]) for s in sets)
                     + f" | {seeds} |")
    return lines


def length_table(runs: dict, s: str) -> list[str]:
    """Length and failure modes for one set (mean over seeds)."""
    lines = [f"**{SET_LABEL.get(s, s)}**", "",
             "| Student \\| method \\| data | acc | median tok | mean tok | mean tok (correct) | trunc | no box | mismatch |",
             "|---" * 8 + "|"]
    for k in sorted(runs, key=_sort_key):
        ms = runs[k].get(s)
        if not ms:
            continue

        def rate(m, reason):  # None for old-format results without a breakdown
            if "reason_counts" not in m or not m["n"]:
                return None
            return m["reason_counts"].get(reason, 0) / m["n"]

        no_box = "no_number" if s.startswith("gsm") and any(
            "no_number" in m.get("reason_counts", {}) for m in ms) else "no_box"
        cells = [
            pct([m["acc"] for m in ms]),
            _tok(_mean(m.get("median_tokens") for m in ms)),
            _tok(_mean(m["mean_tokens"] for m in ms)),
            _tok(_mean(m.get("mean_tokens_correct") for m in ms)),
            pct([m["trunc_rate"] for m in ms]),
            pct([rate(m, no_box) for m in ms]),
            pct([rate(m, "mismatch") for m in ms]),
        ]
        lines.append(f"| {_label(k)} | " + " | ".join(cells) + " |")
    return lines


def gsm_policy_table(runs: dict) -> list[str]:
    """Both GSM8K grading policies side by side (headline = src.eval.grader.GSM_PRIMARY)."""
    lines = ["| Student \\| method \\| data | last number | boxed |", "|---|---|---|"]
    for k in sorted(runs, key=_sort_key):
        ms = runs[k].get("gsm8k_test")
        if ms and "acc_boxed" in ms[0]:
            lines.append(f"| {_label(k)} | {pct([m.get('acc_last_number') for m in ms])} "
                         f"| {pct([m.get('acc_boxed') for m in ms])} |")
    return lines


def robustness_table(runs: dict) -> list[str]:
    """GSM-Symbolic vs the SAME GSM8K questions each variant set was built from.

    Accuracy = mean over seeds; for symbolic sets each seed's value is the mean over its 50
    instance sets, and '±' is the mean (over seeds) of the std across instance sets, the
    spread Mirzadeh et al. report. Drop = matched GSM8K - symbolic (positive = worse)."""
    present = [s for s in SYMBOLIC_SETS if any(s in v for v in runs.values())]
    if not present:
        return []
    head = "| Student \\| method \\| data | " + " | ".join(
        f"GSM8K⊂{SET_LABEL[s]} | {SET_LABEL[s]} | drop" for s in present) + " |"
    lines = [head, "|---" * (1 + 3 * len(present)) + "|"]
    for k in sorted(runs, key=_sort_key):
        per_set = runs[k]
        if not any(s in per_set for s in present):
            continue
        cells = []
        for s in present:
            base = _mean(m.get("matched_to_symbolic", {}).get(s, {}).get("acc")
                         for m in per_set.get("gsm8k_test", []))
            sym = [m["symbolic"] for m in per_set.get(s, []) if "symbolic" in m]
            sym_mean = _mean(x["instance_mean"] for x in sym)
            sym_std = _mean(x["instance_std"] for x in sym)
            cells.append("-" if base is None else f"{100 * base:.1f}")
            cells.append("-" if sym_mean is None else
                         f"{100 * sym_mean:.1f}" + (f" ± {100 * sym_std:.1f}" if sym_std is not None else ""))
            cells.append("-" if base is None or sym_mean is None else f"{100 * (base - sym_mean):+.1f}")
        lines.append(f"| {_label(k)} | " + " | ".join(cells) + " |")
    return lines


def delta_lines(runs: dict, sets: list[str]) -> list[str]:
    lines = []
    groups = sorted({(k[0], k[1]) for k in runs if k[2] in ("long", "short", "small")})
    for student, method in groups:
        for s in sets:
            mean = {}
            for d in ("long", "short", "small"):
                accs = [m["acc"] for m in runs.get((student, method, d), {}).get(s, [])]
                if accs:
                    mean[d] = statistics.mean(accs)
            if {"long", "short"} <= mean.keys():
                lines.append(f"- {student} {method} {SET_LABEL.get(s, s)}: "
                             f"ΔLong = {100 * (mean['long'] - mean['short']):+.1f}")
            if {"short", "small"} <= mean.keys():
                lines.append(f"- {student} {method} {SET_LABEL.get(s, s)}: "
                             f"ΔLarge = {100 * (mean['short'] - mean['small']):+.1f}")
    return lines


def main() -> int:
    runs = load_runs()
    if not runs:
        print("no results yet")
        return 1
    present = {s for v in runs.values() for s in v}
    sets = [s for s in MAIN_SETS if s in present]

    out = ["## Accuracy (%; mean ± std over seeds)", "", *accuracy_table(runs, sets), "",
           "## Learnability gap (percentage points; negative = gap replicated)", "",
           *delta_lines(runs, sets), "",
           "## Length and failure modes (rates as % of all problems)", ""]
    for s in LENGTH_SETS:
        if s in present:
            out += [*length_table(runs, s), ""]
    if (gp := gsm_policy_table(runs))[2:]:
        out += ["## GSM8K under both grading policies", "", *gp, ""]
    if (rob := robustness_table(runs)):
        out += ["## GSM-Symbolic robustness (matched GSM8K subset; drop = GSM8K − Symbolic)", "",
                *rob, ""]
    warnings = stale_warnings(runs)
    if warnings:
        out += ["## WARNINGS (fix before reporting)", "", *(f"- {w}" for w in warnings), ""]
    table = "\n".join(out)
    (RESULTS_DIR / "report_tables.md").write_text(table + "\n")
    print(table)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        s = "math500" if "math500" in present else sets[0]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for k, per_set in runs.items():
            if s not in per_set or k[2] == "other":
                continue
            ms = per_set[s]
            x = _mean(m.get("median_tokens", m["mean_tokens"]) for m in ms)
            y = 100 * statistics.mean(m["acc"] for m in ms)
            ax.scatter(x, y, marker="o" if k[0].startswith("0.5") else "s")
            ax.annotate(_label(k).replace(" | ", " "), (x, y), fontsize=6, xytext=(4, 2),
                        textcoords="offset points")
        ax.set_xlabel("median generated tokens")
        ax.set_ylabel(f"{SET_LABEL.get(s, s)} accuracy (%)")
        ax.set_title("Accuracy vs. output length")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "acc_vs_tokens.png", dpi=200)
        print(f"wrote {RESULTS_DIR / 'acc_vs_tokens.png'}")
    except ImportError:
        print("matplotlib not installed; skipped plot")
    return 0


if __name__ == "__main__":
    sys.exit(main())
