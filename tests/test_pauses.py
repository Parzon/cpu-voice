from cpu_voice.pauses import best_cut, has_speech


def test_the_cut_is_in_the_middle_of_the_longest_pause():
    speech = [0.9] * 10 + [0.1] * 3 + [0.9] * 10 + [0.1] * 7 + [0.9] * 10
    assert best_cut(speech, earliest=0) == 26


def test_a_pause_before_the_earliest_place_does_not_count():
    speech = [0.9] * 5 + [0.1] * 9 + [0.9] * 10 + [0.1] * 3 + [0.9] * 5
    assert best_cut(speech, earliest=20) == 25


def test_of_equal_pauses_the_later_one_wins():
    speech = [0.9] * 5 + [0.1] * 3 + [0.9] * 5 + [0.1] * 3 + [0.9] * 5
    assert best_cut(speech, earliest=0) == 14


def test_somebody_who_never_pauses_is_cut_where_it_sounds_least_like_speech():
    speech = [0.9] * 10 + [0.6] + [0.9] * 10
    assert best_cut(speech, earliest=3) == 10


def test_a_cut_always_moves_forward():
    assert best_cut([0.0], earliest=0) == 1
    assert best_cut([0.9, 0.9], earliest=0) == 1


def test_a_click_is_not_speech():
    assert not has_speech([])
    assert not has_speech([0.0, 0.9, 0.0, 0.9, 0.9, 0.0])
    assert has_speech([0.0, 0.9, 0.9, 0.9, 0.0])
