"""Transcribing with made-up ears: a sample of 0.5 is speech, 0 is silence, and each spoken second is one word."""

import pytest

np = pytest.importorskip("numpy")

from cpu_voice.listen import LONGEST_SECONDS, RATE, Token, transcribe  # noqa: E402


class SecondsAsWords:
    """Hears one word per second of speech, named by a number that is hidden in the sound."""

    def __init__(self):
        self.pieces = []

    def speech(self, sound):
        return [0.9 if abs(frame).max() > 0 else 0.0 for frame in sound.reshape(-1, 512)]

    def hear(self, sound):
        self.pieces.append(len(sound) / RATE)
        tokens = []
        starts = np.flatnonzero(np.diff(np.concatenate(([0.0], sound))) > 0)
        for start in starts:
            tokens += [
                Token(" w", start / RATE, start / RATE),
                Token("ord", start / RATE, start / RATE + 0.5),
            ]
        return tokens


def words(count, speech_seconds=1.0, pause_seconds=1.0):
    one = np.concatenate(
        (
            np.full(int(speech_seconds * RATE), 0.5, np.float32),
            np.zeros(int(pause_seconds * RATE), np.float32),
        )
    )
    return np.tile(one, count)


def blocks(sound, size):
    return (sound[at : at + size] for at in range(0, len(sound), size))


def test_tokens_become_words_with_the_time_of_the_whole_recording():
    transcript = transcribe(blocks(words(3), 1000), SecondsAsWords())
    assert transcript.text == "word word word"
    assert transcript.seconds == 6.0
    assert [(word.start, word.end) for word in transcript.words] == [(0.0, 0.5), (2.0, 2.5), (4.0, 4.5)]


def test_a_long_recording_is_heard_in_pieces_and_no_word_is_lost_or_moved():
    ears = SecondsAsWords()
    transcript = transcribe(blocks(words(300), 64_000), ears)
    assert len(ears.pieces) > 15
    assert max(ears.pieces) <= LONGEST_SECONDS
    assert [word.start for word in transcript.words] == [2.0 * place for place in range(300)]


def test_the_size_of_the_blocks_changes_nothing():
    sound = words(40, 0.7, 0.9)
    results = [transcribe(blocks(sound, size), SecondsAsWords()) for size in (100, 5000, len(sound))]
    assert results[0] == results[1] == results[2]


def test_silence_is_never_given_to_the_model():
    ears = SecondsAsWords()
    transcript = transcribe(blocks(np.zeros(100 * RATE, np.float32), 64_000), ears)
    assert (transcript.text, transcript.words, transcript.seconds) == ("", [], 100.0)
    assert ears.pieces == []


def test_no_sound_at_all_is_an_empty_transcript():
    transcript = transcribe([], SecondsAsWords())
    assert (transcript.text, transcript.words, transcript.seconds) == ("", [], 0.0)


def test_a_word_never_ends_after_the_recording():
    transcript = transcribe([words(1, 0.3, 0)], SecondsAsWords())
    assert transcript.words[0].end == transcript.seconds == 0.3


class Says:
    """Hears the same tokens in every piece."""

    def __init__(self, *tokens):
        self.tokens = [Token(text, place / 10, place / 10 + 0.1) for place, text in enumerate(tokens)]

    def speech(self, sound):
        return [0.9] * (len(sound) // 512)

    def hear(self, sound):
        return self.tokens


def test_signs_the_model_makes_for_itself_are_never_written():
    sound = np.zeros(2 * RATE, np.float32)
    assert (
        transcribe([sound], Says(" Id", "ea", "<unk>", " Paint", " the", " <|en|>", " shed", ".")).text
        == "Idea Paint the shed."
    )
    assert transcribe([sound], Says("<unk>")).text == ""
