"""Answer grader shared by teacher-trace filtering and student evaluation.

    from src.eval.grader import grade
    g = grade(response_text, problem, finish_reason="stop")
    g.outcome   # "correct" | "incorrect" | "no_answer"

One grader for both stages, so filtering and evaluation can never disagree.
Every result records GRADER_VERSION; bump it whenever grading behaviour changes.

Must run in the main thread of a process: math-verify enforces its timeouts with
SIGALRM. Parallelize with processes (multiprocessing / ProcessPoolExecutor), not threads.

Extraction policy (identical for every model and condition):
  1. If the response contains `</think>`, only the text after the last one is used.
     An opened but unclosed `<think>` means the output was cut off: no_answer.
  2. If generation stopped on the length limit (`finish_reason == "length"`): no_answer.
  3. The answer is the content of the last `\\boxed{}` / `\\fbox{}`. There is no
     fallback to "the last number in the text": that is where false positives come from.
     Multi-part answers boxed separately are graded on the last box only (MATH-500
     convention); `n_boxes` is recorded so per-condition differences can be reported.

Equivalence (`answers_match`):
  Both sides get the same light LaTeX normalization (`normalize_latex`), then are
  compared symbolically with math-verify. If symbolic comparison fails or either side
  cannot be parsed, a conservative normalized string comparison is used instead.

  Equations. The prompt asks for a bare final answer, but `label = value` is not
  penalized: a predicted chain `a = b = c` is graded on its last part, so `z = 6-5i`
  is graded as `6-5i` and `7 \\times 8 = 54` as `54`. A reference of the form
  `label = value` (x = 3, f(x) = 2x, m_{\\max} = n^2-n-1) is reduced to its value. A
  reference that is itself an equation (a line, plane or conic: 4x-5y=-50) is compared
  as a whole equation, so any rearrangement or rescaling of it matches; a line given
  as `y = 2x+3` accepts both `2x+3` and `2x - y + 3 = 0`.

  Special cases: word answers (\\text{odd}, \\text{(C)}, labels like CD) and `h:mm`
  answers (8:34 p.m., 19:60) are compared as strings, since math-verify would treat
  them as products of letters or as fractions; base-n answers (52_8) need the same
  digits and the same (or no) base; the symbol `i` is the imaginary unit; a percentage
  is read both as N and N/100 (17\\% matches 17 and 0.17); a reference list with
  repeated entries (-2,-2) needs the same number of entries.
  Decimal approximations matching to 6 decimal places are accepted (library default);
  for references smaller than 1e-3 in magnitude, 6 significant figures are required.

GSM-style sets (gsm8k, gsm_symbolic) are graded under TWO policies, both recorded:
  boxed        `grade()` above (no last-number fallback).
  last_number  `grade_last_number()`: the last number in the answer region, compared
               numerically. This is lm-eval's `flexible-extract`, which Li et al. report;
               the GSM prompt is the bare question and never asks for a box.
  `GSM_PRIMARY` picks which one is the headline `correct`; report the other too.
  Same extraction rules 1-2 as above (truncated / unclosed think -> no_answer) for both.

`grade_record()` is the entry point for the pipeline: it returns the flat per-sample
fields that generation, filtering and evaluation all store.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from dataclasses import dataclass

import sympy
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify
from sympy.logic.boolalg import BooleanAtom

from src.data.answers import last_boxed
from src.data.problems import Problem
from src.prompts import is_gsm

GRADER_VERSION = "1.2"
GSM_PRIMARY = "last_number"  # "last_number" (Li et al. / lm-eval) or "boxed"

# math-verify logs a warning for every unparseable string; we handle those ourselves.
for _name in ("math_verify", "latex2sympy2_extended"):
    logging.getLogger(_name).setLevel(logging.ERROR)

# `malformed_operators` is off on purpose: it mangles `\frac\pi 2` into `\frac{\}{p}i 2`.
# Shorthand is expanded by `_expand_shorthand` below instead.
_PARSE_CONFIG = [
    LatexExtractionConfig(
        normalization_config=NormalizationConfig(
            basic_latex=True, units=True, malformed_operators=False, nits=True, boxed="all"
        )
    )
]
_TIMEOUT_S = 5


@dataclass(frozen=True)
class Grade:
    outcome: str  # "correct" | "incorrect" | "no_answer"
    reason: str  # "match" | "mismatch" | "timeout" | "truncated" | "no_box"
    # Last boxed content: kept when truncated by the length limit (for analysis); None
    # when there is no box or the response ended inside an unclosed <think>.
    extracted: str | None
    method: str | None  # "symbolic" | "string" when correct, else None
    n_boxes: int  # boxes in the graded part of the response
    version: str = GRADER_VERSION


class GradingTimeout(Exception):
    """math-verify hit its time limit while parsing or comparing."""


# --------------------------------------------------------------------------- extraction

_BOX_RE = re.compile(r"\\(?:boxed|fbox)(?![a-zA-Z])")


def extract_answer(response: str, finish_reason: str | None = None) -> tuple[str | None, str | None, int]:
    """Return (answer, no_answer_reason, n_boxes) following the module's extraction policy."""
    text = response
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return None, "truncated", 0
    n_boxes = len(_BOX_RE.findall(text))
    answer = last_boxed(text)
    if finish_reason == "length":
        return answer, "truncated", n_boxes
    if answer is None or not answer.strip():
        return None, "no_box", n_boxes
    return answer, None, n_boxes


# --------------------------------------------------------------------------- normalization


def _read_arg(s: str, i: int) -> tuple[str, int] | None:
    """Read one LaTeX argument at s[i:] (skipping spaces): `{...}`, `\\cmd`, or one char."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return None
    if s[i] == "{":
        depth = 0
        for j in range(i, len(s)):
            if s[j] == "\\":
                continue
            if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
                depth += 1
            elif s[j] == "}" and s[j - 1] != "\\":
                depth -= 1
                if depth == 0:
                    return s[i + 1 : j], j + 1
        return None
    if s[i] == "\\":
        m = re.match(r"\\[a-zA-Z]+", s[i:])
        if m:
            return m.group(0), i + len(m.group(0))
        return s[i : i + 2], i + 2
    if s[i] in "}^_&":
        return None
    return s[i], i + 1


_SHORTHAND_CMD = re.compile(r"\\(dfrac|tfrac|frac|sqrt)(?![a-zA-Z])")


def _expand_shorthand(s: str) -> str:
    """`\\frac32` -> `\\frac{3}{2}`, `\\frac\\pi 2` -> `\\frac{\\pi}{2}`, `\\sqrt2` -> `\\sqrt{2}`,
    `\\sqrt[3]2` -> `\\sqrt[3]{2}`; `\\dfrac`/`\\tfrac` become `\\frac`. Braced forms are unchanged."""
    out, i = [], 0
    while True:
        m = _SHORTHAND_CMD.search(s, i)
        if not m:
            out.append(s[i:])
            return "".join(out)
        out.append(s[i : m.start()])
        cmd, j = m.group(1), m.end()
        if cmd == "sqrt":
            index = ""
            k = j
            while k < len(s) and s[k] == " ":
                k += 1
            if k < len(s) and s[k] == "[":
                close = s.find("]", k)
                if close != -1:
                    index, j = s[k : close + 1], close + 1
            arg = _read_arg(s, j)
            if arg is None:
                out.append(s[m.start() : j])
                i = j
                continue
            out.append(f"\\sqrt{index}{{{_expand_shorthand(arg[0])}}}")
            i = arg[1]
        else:
            num = _read_arg(s, j)
            den = _read_arg(s, num[1]) if num else None
            if num is None or den is None:
                out.append("\\frac")
                i = j
                continue
            out.append(f"\\frac{{{_expand_shorthand(num[0])}}}{{{_expand_shorthand(den[0])}}}")
            i = den[1]


def _remove_phantom(s: str) -> str:
    """Drop `\\phantom{...}` / `\\phantom -` (invisible spacing used to align matrices)."""
    while (m := re.search(r"\\[hv]?phantom(?![a-zA-Z])", s)) is not None:
        arg = _read_arg(s, m.end())
        s = s[: m.start()] + (s[arg[1] :] if arg else s[m.end() :])
    return s


# Thousands separators between digit groups: '29,\!322', '11,\! 111', '1\,000', '1{,}000'.
_THOUSANDS = re.compile(r"(\d)(?:\s*,\s*\\!\s*|\\,|\{,\})(\d{3})")
# Trailing spacing commands and punctuation: '42\,', '-\frac{5}{3}.', '\text{(E)},', '5\quad'.
_TRAILING = re.compile(r"(?:\s|(?<!\\)\\[,;:! ]|\\q?quad(?![a-zA-Z])|[.,;:])+$")


def normalize_latex(ans: str, keep_percent: bool = False) -> str:
    """Light, meaning-preserving cleanup applied to both reference and prediction.

    `keep_percent` leaves the percent sign in place (callers that need to know an
    answer was a percentage, see `_expressions`)."""
    s = ans.strip()
    s = re.sub(r"(?<!\\)\$", "", s)  # stray math delimiters ($18 inside a box)
    s = re.sub(r"^\\(?:approx|sim)\s*", "", s)  # '\approx 8.24 mph'
    if not keep_percent:
        s = re.sub(r"\\?%", "", s)  # percent sign: 17\% -> 17
    while _THOUSANDS.search(s):
        s = _THOUSANDS.sub(r"\1\2", s)
    s = s.replace("\\!", "")
    s = re.sub(r"(?<!\\)~", " ", s)  # non-breaking space: '10~\text{cm}'
    s = s.replace("{:}", ":")  # '8{:}34'
    s = re.sub(r"\\degree(?![a-zA-Z])", r"^\\circ", s)  # '90\degree' (gensymb)
    # bold numbers, AIME/AMC solution style: '\textbf{033}', '\textbf{(023) }' -> '033', '023'
    s = re.sub(r"\\(?:textbf|mathbf)\s*\{\s*\(?\s*(-?\d+(?:\.\d+)?)\s*\)?\s*\}", r"\1", s)
    s = _remove_phantom(s)
    s = _expand_shorthand(s)
    s = _TRAILING.sub("", s)
    return s.strip()


_TEXT_CMD = re.compile(r"\\(?:text|textbf|mathrm|mathbf|mbox|operatorname)\s*\{([^{}]*)\}")


def string_key(ans: str) -> str:
    """Conservative string form for the fallback comparison (after `normalize_latex`)."""
    s = normalize_latex(ans)
    s = _TEXT_CMD.sub(r"\1", s)
    s = re.sub(r"\\left|\\right|\\[,;: ]|\\displaystyle", "", s)
    s = re.sub(r"\^\{?\\circ\}?|°", "", s)
    s = re.sub(r"\s+", "", s)
    return s.lower()


def _word_key(ans: str, reference: bool = True) -> str | None:
    """'\\text{(C)}' -> 'c', '\\text{odd}' -> 'odd'; None if `ans` is not a word answer.

    Word answers are compared as strings: math-verify reads a bare word as a product
    of single-letter symbols, so anagrams would otherwise match. A *reference* counts
    as a word answer only if it is wrapped (\\text{..}, '(C)', \\overline{CD}) or is 2+
    uppercase letters (point/segment labels such as 'CD', 'LQSX'); lowercase letters
    ('xy', 'i') are algebra and go through symbolic comparison. A *prediction* is
    reduced the same way without that restriction, so 'C' matches '\\text{(C)}'."""
    s = normalize_latex(ans)
    s, n_overline = re.subn(r"\\overline\s*\{([A-Za-z]+)\}", r"\1", s)
    wrapped = bool(n_overline) or bool(_TEXT_CMD.search(s)) or bool(re.fullmatch(r"\(?[A-Za-z]\)", s))
    s = _TEXT_CMD.sub(r"\1", s)
    s = re.sub(r"[\s()]", "", s)
    if not re.fullmatch(r"[A-Za-z]+", s):
        return None
    if not reference or wrapped or re.fullmatch(r"[A-Z]{2,}", s):
        return s.lower()
    return None


def _is_choice_letter(ans: str) -> bool:
    """'(A)', '\\text{(A)}', '\\textbf{(A)}': a multiple-choice letter, never an algebraic symbol."""
    s = _TEXT_CMD.sub(r"\1", normalize_latex(ans)).replace(" ", "")
    return bool(re.fullmatch(r"\([A-Za-z]\)", s))


_TIME_RE = re.compile(r"(\d{1,2})\s*:\s*(\d{2})(?:\s*\\?(?:text\s*\{)?\s*([ap])\.?\s*m\.?)?", re.I)


def _time_key(ans: str) -> str | None:
    """'8:34 \\text{ p.m.}' -> '8:34p', '05:00' -> '5:00'; None if `ans` is not `h:mm`.

    Covers clock times and `a:b` ratios with a two-digit second part ('19:60').
    math-verify would read both as fractions (8:34 == 4:17), so they are compared
    as strings instead."""
    s = normalize_latex(ans).replace("\\text{", "").replace("}", "")
    s = re.sub(r"\\[,;: ]", " ", s).strip()
    m = _TIME_RE.fullmatch(s)
    if not m:
        return None
    return f"{int(m.group(1))}:{m.group(2)}{(m.group(3) or '').lower()}"


_BASE_RE = re.compile(r"([0-9A-Za-z]+)_\{?(\d+)\}?")


def _base_key(ans: str, reference: bool = True) -> tuple[str, int | None] | None:
    """'52_8' -> ('52', 8), '\\text{A5}_{11}' -> ('A5', 11); None if not a base-n numeral.

    math-verify ignores the subscript (52_8 == 52_9), so these are compared as
    strings. A prediction may also be bare digits ('52' -> ('52', None))."""
    s = _TEXT_CMD.sub(r"\1", normalize_latex(ans)).replace(" ", "")
    s = re.sub(r"^\((.*)\)(?=_)", r"\1", s)  # '(52)_8'
    m = _BASE_RE.fullmatch(s)
    if m:
        digits, base = m.group(1).upper(), int(m.group(2))
        if 2 <= base <= 36 and all(int(c, 36) < base for c in digits):
            return digits, base
        return None
    if not reference and re.fullmatch(r"[0-9A-Za-z]+", s):
        return s.upper(), None
    return None


# --------------------------------------------------------------------------- structure


def _top_level(s: str, chars: str) -> list[int]:
    """Indices of `chars` outside any (), [], {} grouping."""
    depth, out = 0, []
    for i, c in enumerate(s):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(depth - 1, 0)
        elif depth == 0 and c in chars:
            out.append(i)
    return out


def _list_commas(s: str) -> list[int]:
    """Top-level commas that separate list items (not '1,234' thousands separators)."""
    return [i for i in _top_level(s, ",") if not (i and s[i - 1].isdigit() and re.match(r",\d{3}(?!\d)", s[i:]))]


def _split_equation(s: str) -> list[str] | None:
    """Parts of a chain 'a = b = c' split on top-level '='; None if `s` is not one.

    '<=', '>=', '!=', '==' are not split. Lists and systems ('x=1, y=2') are not
    chains and are compared whole."""
    if _list_commas(s):
        return None
    eqs = [
        i for i in _top_level(s, "=")
        if (i == 0 or s[i - 1] not in "<>!=:") and s[i + 1 : i + 2] != "="
    ]
    if not eqs:
        return None
    bounds = [-1, *eqs, len(s)]
    parts = [s[a + 1 : b].strip() for a, b in zip(bounds, bounds[1:])]
    return parts if all(parts) else None


def _is_label(s: str) -> bool:
    """A name being assigned a value ('x', 'f(x)', 'm_{\\max}', 'P(\\text{red})', 'AB'),
    as opposed to an expression ('2x', 'x^2+y^2', '4x-5y')."""
    s = s.strip()
    return bool(s) and not s[0].isdigit() and not re.search(r"[+\-*/^]|\\(?:cdot|times|div)(?![a-zA-Z])", s)


# --------------------------------------------------------------------------- comparison


def _imaginary_unit(x):
    """Map the symbol `i` to sympy's imaginary unit.

    math-verify parses `i` as a plain symbol, and with different assumptions depending
    on notation ('6i' vs '6\\cdot i'), so those would not even equal each other, and
    i^2 would not equal -1. Equations are rebuilt unevaluated: substituting into
    Eq(z, 6-5i) as a whole would let sympy decide it is False for a real z."""
    if isinstance(x, str):
        return x
    if isinstance(x, sympy.core.relational.Relational):
        return x.func(_imaginary_unit(x.lhs), _imaginary_unit(x.rhs), evaluate=False)
    syms = [s for s in getattr(x, "free_symbols", ()) if getattr(s, "name", None) == "i"]
    return x.subs({s: sympy.I for s in syms}) if syms else x


def _parse(ans: str) -> list:
    start = time.monotonic()
    parsed = parse(f"${ans}$", _PARSE_CONFIG, parsing_timeout=_TIMEOUT_S)
    if not parsed and time.monotonic() - start >= _TIMEOUT_S:
        raise GradingTimeout(f"parsing {ans[:80]!r}")
    # A bare True/False means sympy evaluated a relation; it is not an answer.
    return [_imaginary_unit(x) for x in parsed if not isinstance(x, BooleanAtom)]


def _verify(gold: list, target: list) -> bool:
    start = time.monotonic()
    ok = verify(gold, target, timeout_seconds=_TIMEOUT_S)
    if not ok and time.monotonic() - start >= _TIMEOUT_S:
        raise GradingTimeout("comparison")
    return ok


def _is_symbolic(parsed: list) -> bool:
    return any(not isinstance(x, str) for x in parsed)


_PERCENT_NUMBER = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\\[,;: ]\s*)*\\?%")


def _expressions(raw: str) -> list[str]:
    """Normalized expressions to try for an answer: one, or two for a percentage.

    A percentage is read both ways, '17\\%' as 17 and as 17/100, so '17', '0.17' and
    '17\\%' all match each other. This mirrors math-verify's own percent handling,
    which needs antlr >= 4.13; our env pins 4.9.3 (omegaconf), whose LaTeX grammar
    has no '%', so `normalize_latex` strips the sign and the /100 reading is added
    here. Each 'N%' is rescaled in place ('20\\%+5' -> '\\frac{20}{100}+5'); if '%'
    does not follow a plain number, the whole expression is divided by 100."""
    plain = normalize_latex(raw)
    if "%" not in raw:
        return [plain]
    scaled = _PERCENT_NUMBER.sub(r"\\frac{\1}{100}", raw)
    return [plain, normalize_latex(scaled) if scaled != raw else f"\\frac{{{plain}}}{{100}}"]


def _readings(exprs: list[str]) -> list[tuple]:
    """Symbolic parses of the given expressions; unparseable ones are dropped."""
    return [tuple(p) for p in (_parse(e) for e in exprs) if _is_symbolic(p)]


def _free_symbols(readings) -> bool:
    return any(getattr(x, "free_symbols", None) for r in readings for x in r if not isinstance(x, str))


@dataclass(frozen=True)
class Reference:
    """A reference answer prepared once (parsing is the expensive part)."""

    raw: str
    norm: str
    values: tuple  # parses of the answer's value (the value of 'x = 3'); may be empty
    equations: tuple  # parses of the whole answer when it is an equation; may be empty
    keys: tuple  # (string key of the whole answer, string key of its value)
    word: str | None
    time: str | None
    base: tuple | None
    n_items: int | None  # entry count to enforce when the reference list repeats entries
    single_number: bool
    tolerance: float | None

    @property
    def symbolic(self) -> bool:
        return bool(self.values or self.equations)


def _prepare_reference(answer: str, tolerance: float | None) -> Reference:
    norm = normalize_latex(answer)
    pre = normalize_latex(answer, keep_percent=True)
    parts = _split_equation(pre)
    value_src, values, equations = answer, (), ()
    if parts is None:
        values = tuple(_readings(_expressions(answer)))
    elif all(_is_label(p) for p in parts[:-1]):
        # 'x = 3', 'f(x) = 2x', 'm_{\max} = n^2-n-1': the answer is the value. When the
        # value has variables ('y = 2x+3') it may also be a curve, so the equation is
        # kept as well and rearrangements of it match.
        value_src = parts[-1]
        values = tuple(_readings(_expressions(value_src)))
        if _free_symbols(values):
            equations = tuple(_readings([pre]))
    else:
        per_part = [_readings(_expressions(p)) for p in parts]
        if all(per_part) and not _free_symbols(r for rs in per_part for r in rs):
            # '0.56 = 56\%': one value stated two ways; either side is the answer.
            values = tuple(r for rs in per_part for r in rs)
        else:
            equations = tuple(_readings([pre]))  # '4x-5y=-50', 'x^2+y^2=13'
    value_norm = normalize_latex(value_src)
    items = [string_key(x) for x in _split_at(norm, _list_commas(norm))]
    return Reference(
        raw=answer,
        norm=norm,
        values=values,
        equations=equations,
        keys=(string_key(answer), string_key(value_src)),
        word=_word_key(answer),
        time=_time_key(answer),
        base=_base_key(answer),
        n_items=len(items) if len(set(items)) < len(items) else None,
        single_number=bool(re.fullmatch(r"-?\d+(\.\d+)?", value_norm)),
        tolerance=tolerance,
    )


_REF_CACHE: dict[tuple[str, float | None], Reference] = {}


def prepare_reference(answer: str, tolerance: float | None = None) -> Reference:
    """Prepared reference, cached per (answer, tolerance). A reference whose parsing
    timed out raises `GradingTimeout` and is not cached, so a later call retries it."""
    key = (answer, tolerance)
    ref = _REF_CACHE.get(key)
    if ref is None:
        ref = _REF_CACHE[key] = _prepare_reference(answer, tolerance)
    return ref


def _split_at(s: str, idx: list[int]) -> list[str]:
    bounds = [-1, *idx, len(s)]
    return [s[a + 1 : b].strip() for a, b in zip(bounds, bounds[1:])]


def _number(parsed) -> float | None:
    for x in parsed:
        if not isinstance(x, str) and getattr(x, "is_number", False):
            try:
                return float(x)
            except (TypeError, ValueError):
                return None
    return None


def answers_match(ref: Reference, pred: str) -> str | None:
    """'symbolic' or 'string' if `pred` is equivalent to `ref`, else None.

    Raises `GradingTimeout` if math-verify runs out of time."""
    pre = normalize_latex(pred, keep_percent=True)
    parts = _split_equation(pre)
    value = parts[-1] if parts else pred  # 'z = 6-5i' is graded as '6-5i'
    candidates = (pred, value) if parts else (pred,)

    if ref.word is not None:
        return "string" if any(_word_key(c, reference=False) == ref.word for c in candidates) else None
    if ref.time is not None:
        return "string" if any(_time_key(c) == ref.time for c in candidates) else None
    if ref.base is not None:
        b = _base_key(value, reference=False)
        ok = b is not None and b[0] == ref.base[0] and b[1] in (None, ref.base[1])
        return "string" if ok else None
    if _is_choice_letter(value):  # '\text{(A)}' is an option letter, not the symbol a
        return None

    value_norm = normalize_latex(value)
    if ref.n_items is not None and len(_list_commas(value_norm)) + 1 != ref.n_items:
        return None  # '-2,-2' must not match '-2'

    exprs = _expressions(value)
    if ref.single_number:  # '1,234' is a number here, not a two-element list
        exprs = [e.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", e) else e for e in exprs]
    for r in ref.values:
        a = _number(r)
        for q in _readings(exprs):
            b = _number(q)
            if a is not None and b is not None:
                if ref.tolerance is not None and abs(a - b) <= ref.tolerance:
                    return "symbolic"
                if 0 < abs(a) < 1e-3:
                    # 6-decimal-place rounding cannot tell 1.6e-19 from 3.2e-19.
                    if math.isclose(a, b, rel_tol=5e-6):
                        return "symbolic"
                    continue
            if _verify(list(r), list(q)):
                return "symbolic"
    if ref.equations and parts:
        for q in _readings([pre]):
            for r in ref.equations:
                if _verify(list(r), list(q)):
                    return "symbolic"

    # Identical normalized strings are equal even when parsing fails or misreads them.
    full_key, value_key = ref.keys
    if full_key and string_key(pred) == full_key:
        return "string"
    if value_key and string_key(value) == value_key:
        return "string"
    return None


# --------------------------------------------------------------------------- entry point


def _tolerance(problem: Problem) -> float | None:
    err = problem.meta.get("error")  # OlympiadBench's per-problem numeric tolerance
    try:
        return float(err) if err not in (None, "") else None
    except (TypeError, ValueError):
        return None


def grade(response: str, problem: Problem, finish_reason: str | None = None) -> Grade:
    """Grade one model response against `problem.answer`.

    A math-verify timeout is reported as outcome "incorrect" with reason "timeout"
    (count these separately; they are not evidence the answer is wrong)."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("grade() uses SIGALRM timeouts; call it from the main thread (use processes, not threads)")
    answer, no_answer, n_boxes = extract_answer(response, finish_reason)
    if no_answer is not None:
        return Grade("no_answer", no_answer, answer, None, n_boxes)
    try:
        ref = prepare_reference(problem.answer, _tolerance(problem))
        method = answers_match(ref, answer)
    except GradingTimeout:
        return Grade("incorrect", "timeout", answer, None, n_boxes)
    if method:
        return Grade("correct", "match", answer, method, n_boxes)
    return Grade("incorrect", "mismatch", answer, None, n_boxes)


# --------------------------------------------------------------------------- GSM last number

# lm-eval gsm8k `flexible-extract` pattern, as used by Li et al.
_NUMBER_RE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")


def extract_last_number(text: str) -> str | None:
    """Last number in `text` ('$1,000.' -> '1000'). If the last match is junk (a lone
    '$.' or '-'), the previous real number is used; lm-eval would mark it wrong. Rare."""
    for g1, g2 in reversed(_NUMBER_RE.findall(text)):
        num = (g1 or g2).replace("$", "").replace(",", "").rstrip(".")
        if num not in ("", "-"):
            return num
    return None


def _numbers_equal(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def grade_last_number(response: str, problem: Problem, finish_reason: str | None = None) -> Grade:
    """GSM `flexible-extract` policy: last number in the answer region, numeric match."""
    text = response
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return Grade("no_answer", "truncated", None, None, 0)
    n_boxes = len(_BOX_RE.findall(text))
    pred = extract_last_number(text)
    if finish_reason == "length":
        return Grade("no_answer", "truncated", pred, None, n_boxes)
    if pred is None:
        return Grade("no_answer", "no_number", None, None, n_boxes)
    if _numbers_equal(pred, problem.answer):
        return Grade("correct", "match", pred, "numeric", n_boxes)
    return Grade("incorrect", "mismatch", pred, None, n_boxes)


# --------------------------------------------------------------------------- pipeline record


def grade_record(response: str, problem: Problem, finish_reason: str | None = None) -> dict:
    """Flat per-sample grading fields stored by generation, filtering and evaluation.

    Always: correct, outcome, reason, pred, method, n_boxes, grader_version.
    GSM-style sources also get correct_boxed / correct_last_number (and the
    last-number pred); `correct` is the `GSM_PRIMARY` one."""
    g = grade(response, problem, finish_reason)
    if not is_gsm(problem.source):
        chosen, extra = g, {}
    else:
        ln = grade_last_number(response, problem, finish_reason)
        chosen = ln if GSM_PRIMARY == "last_number" else g
        extra = {
            "correct_boxed": g.outcome == "correct",
            "correct_last_number": ln.outcome == "correct",
            "pred_boxed": g.extracted,
            "pred_last_number": ln.extracted,
        }
    return {
        "correct": chosen.outcome == "correct",
        "outcome": chosen.outcome,
        "reason": chosen.reason,
        "pred": chosen.extracted,
        "method": chosen.method,
        "n_boxes": chosen.n_boxes,
        "grader_version": GRADER_VERSION,
        **extra,
    }
