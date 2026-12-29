import math

import pytest

np = pytest.importorskip("numpy")

from cpu_voice.expecting import MARGIN, choose, log_probabilities  # noqa: E402

BLANK, YES, NO, STOP = 0, 1, 2, 3


def model(chances):
    """A model that hears `chances[t]` at moment t whatever was said before, and counts how often it is asked."""
    table, asked = np.log(np.array(chances, float)), []

    def step(piece, state):
        asked.append((piece, state))
        return table, state + 1

    return step, asked


def test_the_best_way_through_time_is_found():
    step, _ = model([[0.7, 0.1, 0.1, 0.1], [0.2, 0.6, 0.1, 0.1], [0.9, 0.05, 0.03, 0.02]])
    silence, yes, no = log_probabilities([(), (YES,), (NO,)], step, 0, BLANK)
    assert silence == pytest.approx(math.log(0.7 * 0.2 * 0.9))
    assert yes == pytest.approx(math.log(0.7 * 0.6 * 0.2 * 0.9))
    assert yes > no


def test_pieces_come_in_order_and_may_share_a_moment():
    step, _ = model([[0.1, 0.8, 0.05, 0.05], [0.1, 0.05, 0.8, 0.05]])
    forwards, backwards = log_probabilities([(YES, NO), (NO, YES)], step, 0, BLANK)
    assert forwards == pytest.approx(math.log(0.8 * 0.1 * 0.8 * 0.1))
    assert backwards < forwards


def test_texts_that_begin_alike_share_the_work():
    step, asked = model([[0.25] * 4] * 3)
    log_probabilities([(YES,), (YES, NO), (YES, STOP)], step, 0, BLANK)
    assert len(asked) == 4
    assert asked[1] == (YES, 1)


def test_a_phrase_counts_only_when_it_is_nearly_as_likely_as_the_text():
    assert choose(-5.0, {"yes": -9.0, "no": -5.0 - MARGIN}) == "no"
    assert choose(-5.0, {"yes": -9.0, "no": -5.1 - MARGIN}) is None
    assert choose(-5.0, {}) is None
