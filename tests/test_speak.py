"""Speaking with a made-up voice: every phoneme is a tone of 50 ms, every punctuation mark and space is silence."""

import wave

import pytest

np = pytest.importorskip("numpy")

from cpu_voice.batches import Sounded  # noqa: E402
from cpu_voice.errors import VoiceError  # noqa: E402
from cpu_voice.sound import WavFile, at_loudness, loudness, silences, sounding_part  # noqa: E402
from cpu_voice.speak import LOUDNESS, RATE, Take, speak  # noqa: E402

STEP = RATE // 20
QUIET = " ,.;:!?—"


class Tones:
    def __init__(self):
        self.said = []

    def say(self, phonemes):
        self.said.append(phonemes)
        tone = 0.3 * np.sin(np.arange(STEP) * 2 * np.pi * 400 / RATE).astype(np.float32)
        parts = [np.zeros(STEP, np.float32) if letter in QUIET else tone for letter in phonemes]
        return Take(np.concatenate(parts), np.arange(len(phonemes) + 1) * float(STEP))


def letters(sentence):
    return [Sounded(word.index, word.text) for word in sentence.words]


def say(text):
    sound, mouth = [], Tones()
    spoken = speak(text, letters, mouth, sound.append)
    return spoken, np.concatenate(sound), mouth


def test_the_words_are_those_of_the_text_in_order():
    text = "Hello, dear  world — this\nis 24 GB.\n\nGoodbye 🎉"
    spoken, sound, _ = say(text)
    assert [word.word for word in spoken.words] == text.split()
    assert spoken.seconds == pytest.approx(len(sound) / RATE, abs=0.001)
    edges = [edge for word in spoken.words for edge in (word.start, word.end)]
    assert edges == sorted(edges)
    assert edges[-1] <= spoken.seconds


def test_a_word_is_timed_where_it_sounds():
    spoken, sound, _ = say("Aaaa, bbbb, cccc.")
    for word in spoken.words:
        begin, end = int(word.start * RATE), int(word.end * RATE)
        assert np.abs(sound[begin : begin + STEP]).max() > 0.1
        assert np.abs(sound[end - STEP : end]).max() > 0.1
        assert word.end - word.start == pytest.approx(0.2, abs=0.02)


def test_a_voice_that_gives_no_times_still_speaks():
    class Untimed(Tones):
        def say(self, phonemes):
            return Take(super().say(phonemes).sound, None)

    sound = []
    spoken = speak("Hello dear world", letters, Untimed(), sound.append)
    assert spoken.words == []
    assert spoken.seconds == pytest.approx(sum(map(len, sound)) / RATE, abs=0.001)


def test_words_without_sound_last_no_time_and_unreadable_ones_are_named():
    spoken, _, _ = say("Hello भारत 🎉 world")
    assert [word.word for word in spoken.words if word.start == word.end] == ["भारत", "🎉"]
    assert spoken.unreadable == ["भारत"]


def test_paragraphs_get_a_longer_pause_than_sentences():
    line = "aaaaaaaaa " * 12
    together, _, _ = say(f"{line}. {line}.")
    apart, _, _ = say(f"{line}.\n\n{line}.")
    assert apart.seconds > together.seconds + 0.2


def test_a_long_text_is_said_in_many_batches():
    spoken, _, mouth = say("aaaa bbbb cccc dddd eeee ffff gggg hhhh. " * 200)
    assert len(mouth.said) > 30
    assert max(map(len, mouth.said)) <= 500
    assert len(spoken.words) == 1600


@pytest.mark.parametrize("text", ["", " \n ", "— ... 🎉", "भारत"])
def test_nothing_to_say_is_an_error(text):
    with pytest.raises(VoiceError, match="nothing to say"):
        speak(text, letters, Tones(), lambda _: None)


def test_every_batch_is_equally_loud():
    tone = np.sin(np.arange(RATE * 2) * 0.1).astype(np.float32)
    for level in (0.01, 0.1, 0.9):
        assert loudness(at_loudness(tone * np.float32(level), RATE, LOUDNESS), RATE) == pytest.approx(
            LOUDNESS, abs=0.1
        )


def test_loudness_agrees_with_the_standard():
    """BS.1770: a sine of 997 Hz at full scale in one channel is -3.01 LUFS."""
    sine = np.sin(np.arange(RATE * 5) * 2 * np.pi * 997 / RATE).astype(np.float32)
    assert loudness(sine, RATE) == pytest.approx(-3.01, abs=0.1)
    assert loudness(np.zeros(RATE, np.float32), RATE) == float("-inf")


def test_peaks_are_never_cut_off():
    click = np.zeros(RATE, np.float32)
    click[100:4000] = 0.001
    click[5000] = 0.5
    assert np.abs(at_loudness(click, RATE, LOUDNESS)).max() < 0.9


def test_silences_are_found_between_sounds_only():
    tone, quiet = np.full(RATE, 0.1, np.float32), np.zeros(RATE // 2, np.float32)
    sound = np.concatenate((quiet, tone, quiet, tone, quiet))
    assert sounding_part(sound, RATE) == (RATE // 2, 3 * RATE)
    assert silences(sound, RATE, 0.1) == [(3 * RATE // 2, 2 * RATE)]
    assert silences(tone, RATE, 0.1) == []
    assert sounding_part(quiet, RATE) == (0, 0)


def test_a_sound_file_appears_whole_or_not_at_all(tmp_path):
    out = tmp_path / "news.wav"
    out.write_bytes(b"yesterday")
    with pytest.raises(KeyboardInterrupt), WavFile(out, RATE) as file:
        file.write(np.zeros(100, np.float32))
        raise KeyboardInterrupt
    assert out.read_bytes() == b"yesterday"
    assert list(tmp_path.iterdir()) == [out]
    with WavFile(out, RATE) as file:
        file.write(np.array([0.5, -2.0], np.float32))
    with wave.open(str(out)) as read:
        assert (read.getframerate(), read.getnchannels(), read.getnframes()) == (RATE, 1, 2)
