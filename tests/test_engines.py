"""Which engine speaks. No model is loaded here: the folder is empty, and Kokoro is replaced."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("onnx_asr")
pytest.importorskip("ptts")

from cpu_voice.engines import Engines  # noqa: E402
from cpu_voice.errors import EngineError, VoiceError  # noqa: E402
from cpu_voice.models import FALLBACK_VOICE, KOKORO_VOICES, PHONON_VOICES, VOICES, default_voice  # noqa: E402
from cpu_voice.phonon import spell  # noqa: E402
from cpu_voice.sentences import to_sentences  # noqa: E402
from cpu_voice.speak import Spoken  # noqa: E402


@pytest.fixture
def engines(tmp_path, monkeypatch):
    asked = []

    def kokoro(self, text, voice, write):
        asked.append(voice)
        return Spoken(1.0, [], [], voice)

    monkeypatch.setattr(Engines, "_speak_with_kokoro", kokoro)
    engines = Engines(tmp_path, 1)
    engines.asked = asked
    return engines


def test_when_phonon_cannot_be_loaded_kokoro_speaks_and_says_so(engines, caplog):
    assert engines.speak("Hello", "zoey", lambda _: None).voice == FALLBACK_VOICE
    assert engines.asked == [FALLBACK_VOICE]
    assert "cpu-voice fetch" in caplog.text


def test_an_error_while_phonon_speaks_is_no_reason_for_another_voice(engines, monkeypatch):
    def nothing(self, text, voice, write, *, timed):
        raise VoiceError("there is nothing to say")

    monkeypatch.setattr(Engines, "_speak_with_phonon", nothing)
    with pytest.raises(VoiceError, match="nothing to say"):
        engines.speak("...", "zoey", lambda _: None)
    assert engines.asked == []


def test_a_kokoro_voice_never_asks_for_phonon(engines, monkeypatch):
    monkeypatch.setattr(Engines, "_speak_with_phonon", lambda *_, **__: pytest.fail("asked"))
    assert engines.speak("Hello", "bf_emma", lambda _: None).voice == "bf_emma"


def test_damaged_files_count_as_not_loadable(engines, tmp_path, monkeypatch):
    monkeypatch.setattr("cpu_voice.engines.require", lambda folder, files: None)
    (tmp_path / "phonon").mkdir()
    (tmp_path / "phonon" / "config.json").write_text("{}")
    with pytest.raises(EngineError, match="cannot be loaded"):
        engines._phonon  # noqa: B018
    assert engines.speak("Hello", "zoey", lambda _: None).voice == FALLBACK_VOICE


def test_the_default_voice_can_be_set():
    assert default_voice({}) == "zoey"
    assert default_voice({"CPU_VOICE_DEFAULT": "af_heart"}) == "af_heart"
    with pytest.raises(VoiceError, match="the voices are"):
        default_voice({"CPU_VOICE_DEFAULT": "somebody"})


def test_every_voice_belongs_to_one_engine():
    assert set(VOICES) == {*KOKORO_VOICES, *PHONON_VOICES}
    assert FALLBACK_VOICE in KOKORO_VOICES


def test_words_are_written_as_they_sound_and_keep_their_number():
    (sentence,) = to_sentences("Suresh's Qwen3.5-4B — at 5 p.m.")
    assert [(word.index, word.phonemes) for word in spell(sentence)] == [
        (0, "Sooresh's"), (1, "Kwen three point five, four B"), (2, "—"), (3, "at"), (4, "five"), (5, "P.M."),
    ]  # fmt: skip
