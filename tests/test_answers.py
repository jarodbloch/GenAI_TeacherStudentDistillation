import pytest

from src.data.answers import (
    canonical_decimal,
    canonical_integer,
    gsm_final_answer,
    last_boxed,
    strip_dollars,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"so $\boxed{5}$.", "5"),
        (r"$\boxed{\frac{1}{2}}$", r"\frac{1}{2}"),
        (r"\boxed{\left( 3, \frac{\pi}{2} \right)}", r"\left( 3, \frac{\pi}{2} \right)"),
        (r"first \boxed{1} then \boxed{2}", "2"),  # last box wins
        (r"$\boxed 2$.", "2"),  # brace-less form found in MATH
        (r"\boxed {17}.$$", "17"),
        (r"\fbox{x+1}", "x+1"),
        (r"\boxed{\{1, 2\}}", r"\{1, 2\}"),  # escaped braces don't close the box
        (r"\boxed{}", ""),
        ("no box here", None),
        (r"\boxed{unbalanced", None),
    ],
)
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


def test_gsm_final_answer():
    assert gsm_final_answer("48/2 = 24\n#### 1,234") == "1234"
    assert gsm_final_answer("#### -5") == "-5"
    assert gsm_final_answer("#### 50.0") == "50"
    assert gsm_final_answer("#### 37.50") == "37.5"
    assert gsm_final_answer("no marker") is None


@pytest.mark.parametrize(
    "raw, expected",
    [("50.0", "50"), ("43.75", "43.75"), ("37.50", "37.5"), ("-0.0", "0"), ("100", "100"), ("1e5", "1e5")],
)
def test_canonical_decimal(raw, expected):
    assert canonical_decimal(raw) == expected


def test_strip_dollars_and_integers():
    assert strip_dollars(" $\\frac{1}{2}$ ") == "\\frac{1}{2}"
    assert strip_dollars("$$x$$") == "x"
    assert strip_dollars("27") == "27"
    assert strip_dollars("$a$ and $b$") == "$a$ and $b$"  # two spans: leave alone
    assert strip_dollars("$\\$5$") == "\\$5"  # escaped dollar inside a span
    assert strip_dollars("\\$5") == "\\$5"  # escaped dollar, no span
    assert strip_dollars("$5\\$") == "$5\\$"  # closing '$' is escaped: not a span
    assert strip_dollars("$") == "$"
    assert canonical_integer("033") == "33"
    assert canonical_integer("-0") == "0"
    assert canonical_integer("3.5") == "3.5"
