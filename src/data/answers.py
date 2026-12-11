"""Answer-string extraction shared by data processing and (later) grading.

These functions only *locate* an answer in text and strip presentation wrappers
(`$...$`, `\\boxed{}`, thousands separators). Deciding whether two answers are
mathematically equivalent is the grader's job, not this module's.
"""

from __future__ import annotations

import re

_BOX_COMMANDS = ("\\boxed", "\\fbox")


def _match_brace(text: str, open_idx: int) -> int | None:
    """Index of the `}` matching the `{` at `open_idx`, or None if unbalanced."""
    depth = 0
    i = open_idx
    while i < len(text):
        c = text[i]
        if c == "\\":  # skip escaped char, e.g. \{ or \}
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def last_boxed(text: str) -> str | None:
    """Content of the last `\\boxed{...}` / `\\fbox{...}` in `text` (nested braces OK).

    Also handles the brace-less form `\\boxed 5` (content runs to the next `$` or
    whitespace). Returns None if there is no box or its braces are unbalanced.
    """
    start = max(text.rfind(cmd) for cmd in _BOX_COMMANDS)
    if start < 0:
        return None
    cmd = next(c for c in _BOX_COMMANDS if text.startswith(c, start))
    i = start + len(cmd)
    if i < len(text) and text[i] == " ":
        # `\boxed {17}` or `\boxed 2`
        j = i
        while j < len(text) and text[j] == " ":
            j += 1
        if j < len(text) and text[j] == "{":
            i = j
        else:
            m = re.match(r"[^\s$]+", text[j:])
            return m.group(0).rstrip(".,") if m else None
    if i >= len(text) or text[i] != "{":
        return None
    end = _match_brace(text, i)
    if end is None:
        return None
    return text[i + 1 : end].strip()


def strip_dollars(ans: str) -> str:
    """Remove surrounding `$...$` / `$$...$$` math delimiters and whitespace.

    Only strips when the whole string is a single math span: `$a$ and $b$` is left as is.
    Escaped dollars (`\\$5`) are never treated as delimiters.
    """
    ans = ans.strip()
    for delim in ("$$", "$"):
        if len(ans) > 2 * len(delim) - 1 and ans.startswith(delim) and ans.endswith(delim):
            inner = ans[len(delim) : -len(delim)]
            if not re.search(r"(?<!\\)\$", inner) and not inner.endswith("\\"):
                return inner.strip()
    return ans


def gsm_final_answer(solution: str) -> str | None:
    """Final answer of a GSM8K-style solution (`... #### 1,234`) as a plain number string."""
    if "####" not in solution:
        return None
    ans = solution.rsplit("####", 1)[1].strip()
    return canonical_decimal(ans.replace(",", ""))


def canonical_decimal(ans: str) -> str:
    """'50.0' -> '50', '37.50' -> '37.5' for plain decimals; others are returned unchanged.

    GSM8K writes integer answers as '50' but GSM-Symbolic sometimes writes '50.0'.
    """
    s = ans.strip()
    if re.fullmatch(r"-?\d+\.\d+", s):
        s = s.rstrip("0").rstrip(".")
        return "0" if s == "-0" else s
    return s


def canonical_integer(ans: str) -> str:
    """'033' -> '33' for answers that are integers (AIME); others are returned unchanged."""
    s = ans.strip()
    if re.fullmatch(r"-?\d+", s):
        return str(int(s))
    return s
