import pytest

from cpu_voice.reading import Around, read


@pytest.mark.parametrize(
    ("word", "said"),
    [
        # money
        ("$1", "one dollar"), ("$19.99", "nineteen dollars and ninety-nine cents"), ("$0.50", "fifty cents"), ("$2.00", "two dollars"),
        ("$3.5B", "three point five billion dollars"), ("$10-15", "ten to fifteen dollars"), ("$20/month", "twenty dollars per month"),
        ("₹1,50,000", "one lakh fifty thousand rupees"), ("€1500", "one thousand five hundred euros"),
        # dates and times
        ("2026-12-29", "December twenty-ninth, twenty twenty-six"), ("29/12/2026", "December twenty-ninth, twenty twenty-six"),
        ("1990s", "nineteen nineties"), ("10:05", "ten oh five"), ("9:00", "nine o'clock"), ("14:00", "fourteen hundred"), ("5pm", "five peeyemm"),
        # measures
        ("4.25%", "four point two five percent"), ("5–10%", "five to ten percent"), ("43x", "forty-three times"), ("16GB", "sixteen gigabytes"),
        ("1GB", "one gigabyte"), ("60km/h", "sixty kilometres per hour"), ("25°C", "twenty-five degrees Celsius"), ("21st", "twenty-first"),
        ("30B", "thirty billion"), ("3dB", "three decibels"), ("5G", "five G"), ("-3", "minus three"), ("~5", "about five"), ("10-15", "ten to fifteen"),
        # names
        ("Qwen3.5-4B", "Qwen three point five, four B"), ("GPT-5.2", "GPT five point two"), ("RTX", "RTX"), ("H100", "H one hundred"),
        ("cpu-voice", "CPU voice"), ("x86_64", "x eighty-six, sixty-four"), ("v3.1", "version three point one"), ("FlightDeck", "Flight Deck"),
        ("state-of-the-art", "state-of-the-art"), ("don’t", "don't"), ("GPUs", "GPUs"), ("U.S", "U.S."),
        # addresses
        ("https://github.com/Parzon/cpu-voice", "GitHub dot com slash Parzon slash CPU voice"), ("a@b.com", "a at b dot com"),
        ("https://www.example.org/a?utm_source=x&id=99887766", "example dot org"), ("README.md", "read me dot MD"),
        ("/opt/notes/list.txt", "slash opt slash notes slash list dot text"),
        # signs, and what cannot be said
        ("&", "and"), ("24/7", "twenty-four seven"), ("-", ""), ("***", ""), ("🎉", ""), ("भारत", ""), ("café", "cafe"),
    ],
)  # fmt: skip
def test_read_alone(word, said):
    assert read(word, Around()) == said


@pytest.mark.parametrize(
    ("before", "word", "after", "said"),
    [
        ("on", "29", "December", "the twenty-ninth of"), ("the", "3", "May", "third of"), ("December", "29", "", "twenty-ninth"),
        ("", "29", "people", "twenty-nine"), ("", "$3.5", "billion", "three point five"), ("$3.5", "billion", "deal", "billion dollars"),
        ("24", "GB", "", "gigabytes"), ("the", "GB", "", "GB"), ("RTX", "4090", "", "forty ninety"), ("about", "4090", "", "four thousand and ninety"),
        ("4", "p.m", "", "peeyemm"), ("", "10:30", "am", "ten thirty"),
    ],
)  # fmt: skip
def test_read_with_its_neighbours(before, word, after, said):
    assert read(word, Around(before, after)) == said


@pytest.mark.parametrize(
    "word",
    [
        "9" * 5000,
        "1/2/3/4",
        "$",
        "$$$",
        "://",
        "@",
        "1-",
        "-1-",
        "..",
        "0x1F",
        "a" * 3000,
        "٣٤",
        "²",
        "１２",
        "99/99/2026",
        "25:61",
        "$1.2.3",
        "1,2,3",
    ],
)
def test_strange_words_are_no_error(word):
    assert isinstance(read(word, Around()), str)
