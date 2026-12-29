import pytest

from cpu_voice.phrases import plain, to_phrases, ways_to_write


def test_plain_words():
    assert plain("No, leave it!") == "no leave it"
    assert plain("Don't.") == "don't"
    assert plain("...") == ""


def test_phrases_are_separated_by_commas_and_each_is_there_once():
    assert to_phrases("yes, No ,not now,,YES!") == ["yes", "no", "not now"]
    assert to_phrases("") == []


@pytest.mark.parametrize(
    "wish", ["стоп", "a" * 41, "50 minutes", ",".join(f"word{'x' * n}" for n in range(41))]
)
def test_what_is_no_list_of_english_phrases_is_refused(wish):
    with pytest.raises(ValueError, match="separated by commas"):
        to_phrases(wish)


def test_a_phrase_is_written_in_the_fewest_pieces_with_and_without_a_full_stop():
    numbers = {" N": 1, "o": 2, " No": 3, "t": 4, " Not": 5, " n": 6, " no": 7, "w": 8, " now": 9, ".": 10}
    assert ways_to_write("not now", numbers) == [(5, 9), (5, 9, 10)]
    assert ways_to_write("no", {" No": 3}) == [(3,)]
    assert ways_to_write("zebra", numbers) == []
