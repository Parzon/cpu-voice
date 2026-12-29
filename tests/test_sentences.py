import pytest

from cpu_voice.sentences import to_sentences


def texts(text):
    return [sentence.text for sentence in to_sentences(text)]


def test_every_written_word_is_there_once_and_in_order():
    text = "# Title\n\nDr. Rao paid $3.5 million — wow! 🎉\n- see [this](https://x.com/a)\n\n\n1. one\n\n* * *\nEnd"
    indexes = [word.index for sentence in to_sentences(text) for word in sentence.words]
    assert indexes == list(range(len(text.split())))


def test_a_dot_does_not_always_end_a_sentence():
    assert texts("Dr. Rao met J. Smith of the U.S. Senate, i.e. a friend. They left.") == [
        "doctor Rao met J. Smith of the U.S. Senate, that is a friend.",
        "They left.",
    ]
    assert texts("Come at 5 p.m. We eat at 6 p.m. sharp.") == [
        "Come at five peeyemm.",
        "We eat at six peeyemm sharp.",
    ]


def test_lines_that_were_wrapped_belong_together_but_headings_and_items_do_not():
    assert texts("# News\nA long line\nthat goes on.\n- first\n- second") == [
        "News.", "A long line that goes on.", "first.", "second.",
    ]  # fmt: skip


def test_an_empty_line_ends_a_paragraph():
    sentences = to_sentences("One. Two.\n\nThree")
    assert [sentence.ends_paragraph for sentence in sentences] == [False, True, True]


def test_marks_that_shape_the_voice_stay_and_the_others_go():
    assert texts('**Really?** "Yes," she said (quietly)...') == ["Really?", "Yes, she said (quietly)…"]
    assert texts("Wait - what") == ["Wait — what."]


@pytest.mark.parametrize("text", ["", "   \n\n ", "\n"])
def test_nothing_gives_nothing(text):
    assert to_sentences(text) == []


def test_mar_is_a_month_only_with_a_capital_and_a_dot():
    assert texts("It will mar. the sun. No. 5 is out on Mar. 3.") == [
        "It will mar the sun.",
        "number five is out on March third.",
    ]
