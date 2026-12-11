"""Poster figures for the final experiment (0.5B, 2,000 shared problems, 16k cap).

    python -m src.poster_figs        # writes results/poster/fig1_accuracy.{png,pdf}, fig2_outcomes.{png,pdf}

Fig 1: accuracy by teacher data, SFT (mean +- std over 3 seeds) and GKD (1 seed), zero-shot line.
Fig 2: MATH-500 answer outcomes (correct / wrong / never finished) per condition.
GKD numbers are the laptop re-evals (same GPU as SFT).
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "poster"

# validated categorical slots (dataviz reference palette, light mode)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

CONDS = [("long", "Long CoT\n(8B thinking)"), ("mix_long", "Mix-Long\n(1 Long : 4 Large)"),
         ("short", "Large\n(8B)"), ("mix_large", "Mix-Large\n(1 Large : 4 Small)"),
         ("small", "Small\n(1.7B)")]
SETS = [("math500", "MATH-500"), ("gsm8k_test", "GSM8K")]
SFT = "0.5b_sub2000_{c}_seed{k}"
GKD = "0.5b_gkd-l1-b0.5-sub2000-lap_{c}_seed0"
SEEDS = [0, 1, 2]


def load(run: str, s: str) -> dict | None:
    p = RES / run / f"{s}.json"
    return json.loads(p.read_text()) if p.exists() else None


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)


def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    w = 0.38
    for ax, (s, title) in zip(axes, SETS):
        zs = 100 * load("0.5b_zeroshot", s)["acc"]
        top = max(zs, 30) * 1.18
        ax.set_ylim(0, top)

        def label(ax, x, v, sd, inside_color):
            """Value inside the bar top (below the error bar) when it fits, else above the bar."""
            if v - sd > 0.25 * top:
                ax.text(x, v - sd - 0.015 * top, f"{v:.1f}", ha="center", va="top", fontsize=12.5,
                        color=inside_color, fontweight="bold")
            else:
                ax.text(x, v + sd + 0.015 * top, f"{v:.1f}", ha="center", va="bottom", fontsize=12.5,
                        color=INK, fontweight="bold")
        for i, (c, _) in enumerate(CONDS):
            accs = [100 * load(SFT.format(c=c, k=k), s)["acc"] for k in SEEDS]
            g = load(GKD.format(c=c), s)
            xs = i - w / 2 - 0.01 if g else i
            m, sd = st.mean(accs), st.stdev(accs)
            ax.bar(xs, m, w, color=BLUE, edgecolor="white", lw=2, label="SFT" if i == 0 else None)
            ax.errorbar(xs, m, sd, color=INK, lw=1.5, capsize=4)
            label(ax, xs, m, sd, "white")
            if g:
                gv = 100 * g["acc"]
                xg = i + w / 2 + 0.01
                ax.bar(xg, gv, w, color=ORANGE, edgecolor="white", lw=2,
                       label="GKD on-policy" if c == "short" else None)
                label(ax, xg, gv, 0.0, INK)
        ax.axhline(zs, color=INK, ls=(0, (5, 4)), lw=1.5)
        ax.text(-0.25, zs + 0.012 * top, f"no training: {zs:.1f}", ha="left", va="bottom",
                fontsize=12.5, color=INK)
        ax.set_xticks(range(len(CONDS)), [lab for _, lab in CONDS], fontsize=11.5, color=INK)
        ax.set_title(title, fontsize=16, color=INK, loc="left", fontweight="bold")
        ax.set_ylabel("accuracy (%)", fontsize=13, color=INK2)
        ax.tick_params(axis="y", labelsize=12)
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=13, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Long CoT hurts performance, teacher size doesn't", x=0.01, ha="left",
                 fontsize=18, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def outcomes(runs: list[str]) -> tuple[float, float, float]:
    """(correct, wrong, never finished) as % of MATH-500, averaged over runs."""
    c, w, t = [], [], []
    for r in runs:
        m = load(r, "math500")
        rs, n = m["reason_counts"], m["n"]
        c.append(100 * rs.get("match", 0) / n)
        t.append(100 * rs.get("truncated", 0) / n)
        w.append(100 * (rs.get("mismatch", 0) + rs.get("no_box", 0)) / n)
    return st.mean(c), st.mean(w), st.mean(t)


def fig2():
    rows = [("SFT  Long CoT", [SFT.format(c="long", k=k) for k in SEEDS]),
            ("SFT  Long CoT, 30k cap", ["0.5b_sub2000-cap30k_long_seed0"]),
            ("SFT  Mix-Long", [SFT.format(c="mix_long", k=k) for k in SEEDS]),
            ("SFT  Large", [SFT.format(c="short", k=k) for k in SEEDS]),
            ("SFT  Mix-Large", [SFT.format(c="mix_large", k=k) for k in SEEDS]),
            ("SFT  Small", [SFT.format(c="small", k=k) for k in SEEDS]),
            ("GKD  Large", [GKD.format(c="short")]),
            ("GKD  Small", [GKD.format(c="small")])]
    fig, ax = plt.subplots(figsize=(11, 5.6))
    parts = [("correct", BLUE, "white"), ("wrong answer", AQUA, INK), ("never finished (hit cap)", ORANGE, INK)]
    ys = [0, 1, 2, 3, 4, 5, 6.4, 7.4]   # gap between the SFT and GKD groups
    for y, (lab, runs) in zip(ys, rows):
        vals = outcomes(runs)
        left = 0.0
        for (name, col, txt), v in zip(parts, vals):
            ax.barh(y, v, 0.66, left=left, color=col, edgecolor="white", lw=2, label=name if lab == rows[0][0] else None)
            if v >= 7:
                ax.text(left + 1.2, y, f"{v:.0f}%", va="center", ha="left", fontsize=12, color=txt)
            left += v
    ax.set_yticks(ys, [lab for lab, _ in rows], fontsize=12.5, color=INK)
    ax.set_ylim(ys[-1] + 0.6, ys[0] - 0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=12)
    ax.set_xlabel("share of MATH-500 problems (16k-token cap unless noted)", fontsize=13, color=INK2)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2, length=0)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=3, frameon=False, fontsize=13)
    fig.suptitle("Long-CoT students run out of tokens",
                 x=0.01, ha="left", fontsize=17, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in (("fig1_accuracy", fig1), ("fig2_outcomes", fig2)):
        fig = f()
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"wrote {OUT / name}.png/.pdf")


if __name__ == "__main__":
    main()
