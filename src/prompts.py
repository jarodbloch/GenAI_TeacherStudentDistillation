"""Prompt formatting, shared by trace generation, SFT and evaluation.

Problem text is never edited (see src/data/problems.py); instructions are added here.
We return chat *messages*, not templated strings: each model applies its own chat
template (Qwen3 teachers vs Qwen2.5 students).

Prompts follow Li et al. (2025) / their lm-eval task definitions:
  - MATH-style tasks (teacher generation and eval): MATH_PROMPT below.
  - GSM8K eval: the bare question (their gsm8k_cot_zeroshot task).
  - SFT input: the bare problem (their LLaMA-Factory dataset maps `prompt: problem`).
No system message: each tokenizer's template inserts its default consistently.
"""

from __future__ import annotations

MATH_PROMPT = (
    "Solve the following math problem. Present the final answer in the format: "
    "Final Answer: \\boxed{{your_answer}}.\nProblem: {problem}\nAnswer:"
)

# Eval stop strings used by Li et al. (lm-eval `until`): stop if the model starts
# inventing a new problem. Eval only -- never for teacher generation.
EVAL_STOP = {"math": ["Problem:"], "gsm8k": ["Q:"]}

GSM_SOURCES_PREFIX = ("gsm8k", "gsm_symbolic")


def is_gsm(source: str) -> bool:
    return source.startswith(GSM_SOURCES_PREFIX)


def build_messages(problem: str, source: str, bare: bool = False) -> list[dict]:
    """User turn for one problem. bare=True (or a GSM-style source) -> problem text only."""
    content = problem if (bare or is_gsm(source)) else MATH_PROMPT.format(problem=problem)
    return [{"role": "user", "content": content}]


def eval_stop(source: str) -> list[str]:
    return EVAL_STOP["gsm8k" if is_gsm(source) else "math"]


def prompt_hash() -> str:
    """Short hash of everything in this module that shapes the model input or eval stop."""
    import hashlib
    import json

    blob = json.dumps({"math": MATH_PROMPT, "stop": EVAL_STOP, "gsm": GSM_SOURCES_PREFIX}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
