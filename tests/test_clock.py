import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("onnxruntime")

from cpu_voice.clock import letter_frames  # noqa: E402

NOTHING, A, B = 0, 1, 2


def heard(letters, sure=0.9):
    """The chances of a model that is `sure` of one letter in every frame."""
    chances = np.full((len(letters), 3), (1 - sure) / 2)
    chances[np.arange(len(letters)), letters] = sure
    return np.log(chances).astype(np.float32)


def test_each_letter_begins_where_it_is_first_heard():
    assert letter_frames(heard([0, 0, A, A, 0, B, B, 0]), [A, B], NOTHING) == [2, 5]


def test_two_equal_letters_need_a_gap_between_them():
    assert letter_frames(heard([A, A, 0, A, A]), [A, A], NOTHING) == [0, 3]


def test_a_letter_that_is_not_heard_still_gets_a_place_in_order():
    first, unheard, last = letter_frames(heard([A, A, 0, 0, A, A]), [A, B, A], NOTHING)
    assert first < unheard < last


def test_more_letters_than_frames_are_spread_evenly():
    assert letter_frames(heard([A, B]), [A, B, A, B], NOTHING) == [0, 0, 1, 1]
    assert letter_frames(heard([A, A]), [], NOTHING) == []
