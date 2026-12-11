import pytest

from src.data.problems import Problem
from src.eval.grader import (
    _expand_shorthand,
    answers_match,
    extract_answer,
    grade,
    normalize_latex,
    prepare_reference,
)

# (reference answer, prediction): must be judged EQUAL
EQUIVALENT = [
    # shorthand LaTeX in references (math-verify alone cannot parse these)
    (r"\frac32", r"\frac{3}{2}"), (r"\frac32", "1.5"), (r"\frac32", "3/2"),
    (r"10\sqrt 2", r"10\sqrt{2}"), (r"-3\sqrt5-5", r"-3 \sqrt{5} - 5"), (r"\frac1b", r"\frac{1}{b}"),
    (r"2007 + \frac\pi 2", r"2007 + \frac{\pi}{2}"), (r"\frac \pi4 + 2 - \sqrt2", r"2 + \frac{\pi}{4} - \sqrt{2}"),
    (r"\dfrac{1}{6}", r"\frac{1}{6}"), (r"\frac{16}{5}", "16/5"),
    # units, currency, degrees, percent, thousands separators
    (r"90^\circ", "90"), (r"90^\circ", r"90^{\circ}"), (r"\$18.90", "18.90"), (r"\$18.90", "18.9"),
    (r"\$32,\!348", "32348"), (r"\$32,\!348", "32,348"), (r"\dfrac{2469}{20,\!000}", r"\frac{2469}{20000}"),
    (r"0.25\,\text{ cm}", "0.25"), (r"3\text{ boxes}", "3"), (r"\approx 8.24 \text{ mph}", "8.24"),
    ("1234", "1,234"), ("18", "$18"),
    # percentages read both ways, as math-verify does natively (antlr >= 4.13)
    ("17\\%", "17"), ("17\\%", "0.17"), ("17\\%", "17\\%"), ("17\\%", "17%"), ("17\\%", r"\frac{17}{100}"),
    ("0.17", "17\\%"), ("17", "17\\%"), ("237.5\\%", "2.375"), (r"20 \%", "20"), ("0.56 = 56\\%", "0.56"),
    # punctuation and spacing debris in references
    (r"-\frac{5}{3}.", r"-\frac53"), (r"30^\circ.", "30"),
    (r"\begin{pmatrix} 1 & -1 \\ 1 & \phantom -1 \end{pmatrix}", r"\begin{pmatrix} 1 & -1 \\ 1 & 1 \end{pmatrix}"),
    (r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}", r"\begin{pmatrix}1\\2\end{pmatrix}"),
    # multiple choice, words, labels
    (r"\text{(C)}", "C"), (r"\text{(C)}", "(C)"), (r"\text{(C)}", r"\text{(C)}"), (r"\text{(E)},", "E"),
    (r"\text{Evelyn}", "Evelyn"), (r"\text{Evelyn}", r"\text{evelyn}"), ("CD", "CD"),
    # tuples, sets, intervals, equations
    (r"\left( 3, \frac{\pi}{2} \right)", r"(3, \pi/2)"), ("69,84", "84, 69"), ("1,3,5", "5,1,3"),
    (r"(-\infty, 2]", r"(-\infty,2]"), (r"(-\infty, 0) \cup\{1\}.", r"(-\infty,0)\cup\{1\}"),
    ("x=3", "3"), ("3", "x=3"),
    # clock times and a:b ratios
    (r"8\!:\!34 \text{ p.m.}", r"8:34 \text{ PM}"), (r"05\!:\!00", "5:00"), ("19:60", "19 : 60"), (r"\text{1:03 PM}", "1:03 pm"),
    # algebra and complex numbers
    ("2x+1", "1+2x"), ("ab", r"a\cdot b"), ("xy", "yx"), ("-3 + 6i", "6i - 3"), ("-3 + 6i", r"-3+6\cdot i"),
    ("2i", "(1+i)^2"), ("-1", "i^2"), (r"\frac{7}{5} + \frac{1}{5} i.", r"\frac{7+i}{5}"),
    # labelled reference whose label does not parse (OlympiadBench 1782)
    (r"m_{\max }=n^{2}-n-1", "n^2-n-1"), (r"m_{\max }=n^{2}-n-1", r"m_{\max}=n^{2}-n-1"),
    # expressions only the string fallback can handle
    ("a + b + c", "a+b+c"), ("43_5.", "43_5"),
    # decision: decimal approximations that match to 6 places are accepted
    (r"\frac{1}{3}", "0.3333333"),
    # `label = value` in a prediction is graded on the value (prompt asks for a bare answer,
    # but the label is not penalized)
    ("6-5i", "z=6-5i"), ("6-5i", "z = 6 - 5i"), ("56", r"7 \times 8 = 56"), (r"\frac{1}{2}", r"P(\text{red}) = \frac{1}{2}"),
    ("1200", "x = 1,200"), ("x=3", "x = 3"), ("k = \\frac{-33}{2}", "-16.5"), (r"f(x)=2 x", "2x"), (r"f(x)=2 x", "f(x) = 2x"),
    # equations: rearranged / rescaled forms match; a `y = ...` line also accepts its value
    ("4x-5y=-50", r"y = \frac{4}{5}x + 10"), ("x - 3z = 0", "2x - 6z = 0"), ("x^2 + y^2 = 13", "y^2 + x^2 = 13"),
    ("y = 2x + 3", "2x + 3"), ("y = 2x + 3", "2x - y + 3 = 0"),
    # spacing commands, separators and units
    ("42", r"42\,"), ("20\\%", r"20\,\%"), ("20\\%", "0.2"), ("90^\\circ", r"90\degree"), ("10", r"10~\text{cm}"),
    (r"11,\! 111,\! 111,\! 100", "11111111100"), (r"111, \! 111, \! 111", "111111111"), ("1000", r"1\,000"), ("1000", "1{,}000"),
    (r"8\!:\!34 \text{ p.m.}", r"8{:}34\text{ pm}"), (r"8\!:\!34 \text{ p.m.}", r"8:34\,\text{pm}"),
    (r"\overline{CD}", "CD"), ("CD", r"\overline{CD}"),
    # base-n: same digits, same or omitted base
    ("52_8", "52_{8}"), ("52_8", "52"), (r"\text{A5}_{11}", "A5_{11}"),
    # repeated list entries
    ("-2,-2", "-2, -2"),
    # small values compare to 6 significant figures
    ("1.6\\times10^{-19}", "1.6 \\times 10^{-19}"), (r"\frac{1}{3000}", "0.000333333"),
    # AIME-style bold / zero-padded numbers; labelled string-fallback-only references
    ("33", r"\textbf{033}"), ("23", r"\textbf{(023) }"), ("33", "033"), ("a + b + c", "S = a+b+c"),
]

# (reference answer, prediction): must be judged DIFFERENT
DIFFERENT = [
    ("4", "-4"), (r"30^\circ", r"150^\circ"), ("-10879", "10879"), ("12", "12.5"), ("2", "2,3"),
    (r"\frac{1}{3}", "0.333"),
    ("17\\%", "1700"), ("17\\%", "0.0017"), ("17\\%", "18"), ("0.17", "17"),  # only the two readings
    (r"\text{(A)}", r"\text{(E)}"), (r"\text{odd}", r"\text{even}"),
    (r"\text{Evelyn}", "Evlyne"),  # anagram: word answers must not compare as letter products
    ("LQSX", "QLSX"),  # ordered labels
    (r"\text{(C)}", r"\text{(C) Plane}"),  # decision: option content is not accepted
    ("(1,2)", "(2,1)"), ("[1,2]", "(1,2)"),
    (r"8\!:\!34 \text{ p.m.}", "8:34"), (r"8\!:\!34 \text{ p.m.}", "4:17"), ("19:60", "38:120"),
    ("2x+1", "2x-1"), ("-3 + 6i", "-3 - 6i"),
    # a chain is graded on its last part, never on an earlier one
    ("56", r"7 \times 8 = 54"), ("54", r"54 = 7 \times 8"), ("6-5i", "z = 1 + 2i"), ("z=3-4i", "z=1+2i"),
    # an equation reference is not satisfied by one of its numbers, nor by a different equation
    ("x^2 + y^2 = 13", "13"), ("4x-5y=-50", "-50"), ("y = 2x + 3", "y = 2x + 4"), ("y = 2x + 3", "2x - y + 4 = 0"),
    # base-n, repeated entries, tiny values, option letters
    ("52_8", "52_9"), ("52_8", "42"), ("1,1,2", "1,2"), ("-2,-2", "-2"),
    ("1.6\\times10^{-19}", "3.2\\times10^{-19}"), (r"\frac{1}{3000}", "0.00033"),
    ("a", r"\text{(A)}"), ("a", "(A)"),
]


@pytest.mark.parametrize("ref, pred", EQUIVALENT)
def test_equivalent(ref, pred):
    assert answers_match(prepare_reference(ref), pred) is not None


@pytest.mark.parametrize("ref, pred", DIFFERENT)
def test_different(ref, pred):
    assert answers_match(prepare_reference(ref), pred) is None


@pytest.mark.parametrize(
    "raw, expected",
    [
        (r"\frac32", r"\frac{3}{2}"),
        (r"\dfrac{1}{6}", r"\frac{1}{6}"),
        (r"\frac\pi 2", r"\frac{\pi}{2}"),
        (r"\frac1b", r"\frac{1}{b}"),
        (r"\sqrt2", r"\sqrt{2}"),
        (r"10\sqrt 2", r"10\sqrt{2}"),
        (r"\sqrt[3]2", r"\sqrt[3]{2}"),
        (r"\frac{\sqrt3}{2}", r"\frac{\sqrt{3}}{2}"),
        (r"\frac{a+b}{c}", r"\frac{a+b}{c}"),  # braced forms unchanged
        (r"\sqrt{x}", r"\sqrt{x}"),
        (r"\sqrtx", r"\sqrtx"),  # not \sqrt followed by an argument
    ],
)
def test_expand_shorthand(raw, expected):
    assert _expand_shorthand(raw) == expected


def test_normalize_latex():
    assert normalize_latex(r"\dfrac{1}{29,\!322,\!216}") == r"\frac{1}{29322216}"
    assert normalize_latex(r" -\frac{5}{3}. ") == r"-\frac{5}{3}"
    assert normalize_latex(r"\approx 8.24 \text{ mph}") == r"8.24 \text{ mph}"
    assert normalize_latex("\\$18") == "\\$18"  # escaped dollar kept for math-verify
    assert normalize_latex(r"42\,") == "42"  # trailing spacing command, no dangling backslash
    assert normalize_latex(r"5 \quad") == "5"
    assert normalize_latex(r"11,\! 111,\! 111,\! 100") == "11111111100"
    assert normalize_latex(r"\begin{pmatrix} 1 \\ 2 \\ ") == r"\begin{pmatrix} 1 \\ 2 \\"
    assert normalize_latex(r"20\%", keep_percent=True) == r"20\%"


# ---------------------------------------------------------------- extraction policy


@pytest.mark.parametrize(
    "response, finish, expected",
    [
        (r"so the answer is $\boxed{5}$.", "stop", ("5", None, 1)),
        (r"try \boxed{4}... wait, it is \boxed{-4}", "stop", ("-4", None, 2)),
        ("<think>maybe \\boxed{3}</think>\n\nThe answer is \\boxed{7}.", "stop", ("7", None, 1)),
        ("<think>long reasoning \\boxed{3} and then cut off", "length", (None, "truncated", 0)),
        ("<think>never closed", None, (None, "truncated", 0)),
        (r"so far \boxed{12} but still going", "length", ("12", "truncated", 1)),
        ("The answer is 42.", "stop", (None, "no_box", 0)),  # no last-number fallback
        (r"\boxed{}", "stop", (None, "no_box", 1)),
        (r"\fbox{x+1}", "stop", ("x+1", None, 1)),
    ],
)
def test_extract_answer(response, finish, expected):
    assert extract_answer(response, finish) == expected


def _problem(answer, **meta):
    return Problem(id="t/0", source="t", split="test", problem="q", answer=answer, meta=meta)


def test_grade_outcomes():
    g = grade(r"\boxed{\frac{1}{2}}", _problem(r"\frac12"), "stop")
    assert (g.outcome, g.reason, g.method) == ("correct", "match", "symbolic")
    g = grade(r"\boxed{3}", _problem("4"), "stop")
    assert (g.outcome, g.reason, g.extracted) == ("incorrect", "mismatch", "3")
    g = grade("no box", _problem("4"), "stop")
    assert (g.outcome, g.reason) == ("no_answer", "no_box")
    g = grade(r"\boxed{4} but", _problem("4"), "length")
    assert (g.outcome, g.reason, g.extracted) == ("no_answer", "truncated", "4")
    assert g.version


def test_unclosed_think_has_no_extracted_answer():
    g = grade("<think>\\boxed{4}", _problem("4"), "stop")
    assert (g.outcome, g.reason, g.extracted) == ("no_answer", "truncated", None)


def test_timeout_is_reported_and_not_cached(monkeypatch):
    import src.eval.grader as G

    def slow_verify(gold, target):
        raise G.GradingTimeout("comparison")

    monkeypatch.setattr(G, "_verify", slow_verify)
    g = grade(r"\boxed{x+1}", _problem("1+x"), "stop")
    assert (g.outcome, g.reason, g.extracted) == ("incorrect", "timeout", "x+1")

    def slow_parse(ans):
        raise G.GradingTimeout("parsing")

    monkeypatch.setattr(G, "_parse", slow_parse)
    answer = "a reference that times out"
    with pytest.raises(G.GradingTimeout):
        prepare_reference(answer)
    assert (answer, None) not in G._REF_CACHE  # retried on the next call


def test_grade_rejects_threads():
    import threading

    errors = []

    def run():
        try:
            grade(r"\boxed{4}", _problem("4"), "stop")
        except RuntimeError as e:
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    t.join()
    assert errors


def test_numeric_tolerance_from_meta():
    assert grade(r"\boxed{3.45}", _problem("3.4", error="1e-1"), "stop").outcome == "correct"
    assert grade(r"\boxed{3.6}", _problem("3.4", error="1e-1"), "stop").outcome == "incorrect"
    assert grade(r"\boxed{3.45}", _problem("3.4"), "stop").outcome == "incorrect"


# ---------------------------------------------------------------- GSM last-number policy
from src.eval.grader import GRADER_VERSION, extract_last_number, grade_last_number, grade_record  # noqa: E402


@pytest.mark.parametrize(
    "text, expected",
    [
        ("... so the answer is $1,000.", "1000"),
        ("I got 5 apples then 18", "18"),
        ("costs $18.50.", "18.50"),
        ("answer: -7", "-7"),
        ("ends with 42 $.", "42"),  # junk last match skipped (lm-eval would mark it wrong)
        ("no numbers", None),
    ],
)
def test_extract_last_number(text, expected):
    assert extract_last_number(text) == expected


def _gsm(answer):
    return Problem(id="gsm8k_test/0", source="gsm8k", split="test", problem="q", answer=answer)


@pytest.mark.parametrize(
    "output, gold, finish, correct, correct_boxed, correct_last",
    [
        ("... so the answer is $1,000.", "1000", "stop", True, False, True),
        (r"so \boxed{\$1,000}", "1000", "stop", True, True, True),
        (r"\boxed{18} but then 20", "18", "stop", False, True, False),  # last number != box
        ("18.0", "18", "stop", True, False, True),
        ("<think>18</think> it is 19", "18", "stop", False, False, False),  # think region ignored
        ("the answer is 18", "18", "length", False, False, False),         # truncated
    ],
)
def test_grade_record_gsm(output, gold, finish, correct, correct_boxed, correct_last):
    r = grade_record(output, _gsm(gold), finish)
    assert (r["correct"], r["correct_boxed"], r["correct_last_number"]) == (correct, correct_boxed, correct_last)
    assert r["grader_version"] == GRADER_VERSION


def test_grade_last_number_reasons():
    assert grade_last_number("no digits", _gsm("3"), "stop").reason == "no_number"
    assert grade_last_number("<think>3", _gsm("3"), "stop").reason == "truncated"


def test_grade_record_math_has_no_gsm_fields():
    r = grade_record(r"\boxed{\frac12}", _problem("0.5"), "stop")
    assert r["correct"] and r["method"] == "symbolic" and "correct_boxed" not in r


def test_think_answer_is_ignored():
    out = r"<think>maybe \boxed{4}</think> Final Answer: \boxed{5}"
    assert grade(out, _problem("5"), "stop").outcome == "correct"
    assert grade(out, _problem("4"), "stop").outcome == "incorrect"


# ---------------------------------------------------------------- vs. the processed data
from src.data.problems import EVAL_SETS, PROCESSED_DIR, load_problems  # noqa: E402

needs_processed = pytest.mark.skipif(
    not (PROCESSED_DIR / "math_train.jsonl").exists(),
    reason="processed data missing (run `python -m src.data.process`)",
)


@needs_processed
@pytest.mark.parametrize("name", ["math_train", *EVAL_SETS])
def test_reference_answers_grade_correct(name):
    """Every reference answer, boxed, grades correct against itself under every policy; for
    MATH/GSM8K the reference solution itself does too (MATH: last box; GSM8K: '#### n')."""
    bad = []
    for p in load_problems(name):
        if not grade_record(rf"\boxed{{{p.answer}}}", p, "stop")["correct"]:
            bad.append((p.id, "boxed_answer", p.answer))
        if p.solution and name.startswith(("math", "gsm8k")):
            if not grade_record(p.solution, p, "stop")["correct"]:
                bad.append((p.id, "solution", p.answer))
    assert not bad, bad[:10]
