import pytest

from cpu_voice.numerals import cardinal, in_pairs, ordinal, spoken


@pytest.mark.parametrize(
    ("number", "words"),
    [
        (0, "zero"), (13, "thirteen"), (20, "twenty"), (99, "ninety-nine"), (100, "one hundred"),
        (101, "one hundred and one"), (1001, "one thousand and one"),
        (1_234_567, "one million two hundred and thirty-four thousand five hundred and sixty-seven"),
        (5 * 10**12, "five trillion"),
    ],
)  # fmt: skip
def test_cardinal(number, words):
    assert cardinal(number) == words


def test_indian_numbers():
    assert cardinal(150_000, indian=True) == "one lakh fifty thousand"
    assert cardinal(23_456_789, indian=True).startswith("two crore thirty-four lakh fifty-six thousand")


@pytest.mark.parametrize(
    ("number", "words"),
    [(1, "first"), (5, "fifth"), (12, "twelfth"), (20, "twentieth"), (21, "twenty-first"), (100, "one hundredth"), (32, "thirty-second")],
)  # fmt: skip
def test_ordinal(number, words):
    assert ordinal(number) == words


@pytest.mark.parametrize(
    ("number", "words"),
    [(1905, "nineteen oh five"), (2000, "two thousand"), (2026, "twenty twenty-six"), (2007, "two thousand and seven"), (4090, "forty ninety"), (1900, "nineteen hundred")],
)  # fmt: skip
def test_years(number, words):
    assert in_pairs(number) == words


@pytest.mark.parametrize(
    ("written", "words"),
    [
        ("3.05", "three point zero five"), ("1.2.3", "one point two point three"), (".5", "point five"), ("007", "zero zero seven"),
        ("2,048", "two thousand and forty-eight"), ("1,50,000", "one lakh fifty thousand"), ("3600", "three thousand six hundred"),
        ("12345678901234567890", "one two three four five six seven eight nine zero one two three four five six seven eight nine zero"),
    ],
)  # fmt: skip
def test_numbers_as_written(written, words):
    assert spoken(written) == words
