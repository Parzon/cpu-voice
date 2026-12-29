"""The models put to work: one object that transcribes files and speaks texts, for the command and the server."""

import logging
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from cpu_voice.decode import RATE as LISTENING_RATE
from cpu_voice.decode import decode
from cpu_voice.errors import EngineError, TooLongError, VoiceError
from cpu_voice.listen import Transcript, transcribe
from cpu_voice.models import (
    CLOCK,
    FALLBACK_VOICE,
    KOKORO,
    LISTENING,
    PHONON,
    PHONON_VOICES,
    require,
)
from cpu_voice.speak import Spoken, speak

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from cpu_voice.batches import Sounded
    from cpu_voice.clock import Clock
    from cpu_voice.ears import ListeningModels
    from cpu_voice.mouth import SpeakingModel
    from cpu_voice.phonemes import Pronouncer
    from cpu_voice.phonon import PhononModel
    from cpu_voice.sentences import Sentence


log = logging.getLogger(__name__)


class Engines:
    """Loads each model when it is first needed and then keeps it. Safe to use from several threads.

    The libraries of an engine are imported with it: spaCy alone takes half a second, and only Kokoro needs it.
    """

    def __init__(self, folder: Path, threads: int) -> None:
        self._folder = folder
        self._threads = threads
        self._loading = threading.RLock()
        self._pronouncing = threading.Lock()  # spaCy makes no promise about two threads

    @cached_property
    def _listening(self) -> "ListeningModels":
        require(self._folder, LISTENING)
        from cpu_voice.ears import ListeningModels

        return ListeningModels(self._folder, self._threads)

    @cached_property
    def _phonon(self) -> "PhononModel":
        """Raises EngineError when it cannot be used here: files are missing, or the processor is too old for it."""
        try:
            require(self._folder, PHONON)
            from cpu_voice.phonon import PhononModel

            return PhononModel(self._folder)
        except (VoiceError, ImportError, OSError, RuntimeError, ValueError) as error:
            raise EngineError(f"the engine Phonon cannot be loaded: {error}") from error

    @cached_property
    def _clock(self) -> "Clock":
        require(self._folder, CLOCK)
        from cpu_voice.clock import Clock

        return Clock(self._folder, self._threads)

    @cached_property
    def _kokoro(self) -> "SpeakingModel":
        require(self._folder, KOKORO)
        from cpu_voice.mouth import SpeakingModel

        return SpeakingModel(self._folder, self._threads)

    @cached_property
    def _american(self) -> "Pronouncer":
        return self._pronouncer("spelling-us", british=False)

    @cached_property
    def _british(self) -> "Pronouncer":
        return self._pronouncer("spelling-gb", british=True)

    def _pronouncer(self, spelling: str, *, british: bool) -> "Pronouncer":
        from cpu_voice.phonemes import Pronouncer
        from cpu_voice.spelling import Speller

        return Pronouncer(Speller(self._folder / spelling), british=british)

    def warm_up(self, voice: str) -> None:
        """Load what the usual requests need, and use it once: the first run of a model is its slowest."""
        import numpy as np

        self.speak("Ready when you are.", voice, lambda _: None)
        with self._loading:
            models = self._listening
        ears = models.for_one_recording()
        ears.speech(np.zeros(512, np.float32))
        ears.hear(np.zeros(4 * LISTENING_RATE, np.float32))

    def transcribe(
        self,
        file: Path,
        complaints: list[str],
        most_seconds: float | None = None,
        on_the_way: Callable[[], None] = lambda: None,
        expect: Sequence[str] = (),
    ) -> Transcript:
        """Write down what is said in a file. `on_the_way` is called between pieces and may raise to stop the work.

        Raises TooLongError before any work when there is more sound than `most_seconds`.
        """
        blocks: Iterable[NDArray[np.float32]] = decode(file, complaints)
        if most_seconds is not None:
            blocks = _at_most(blocks, most_seconds)
        with self._loading:
            models = self._listening
        return transcribe(_watched(blocks, on_the_way), models.for_one_recording(), expect)

    def speak(
        self, text: str, voice: str, write: "Callable[[NDArray[np.float32]], None]", *, timed: bool = False
    ) -> Spoken:
        """Say a text with one of VOICES. `write` gets the sound piece by piece and may raise to stop the work.

        `Spoken.words` is filled when `timed`; with Phonon that takes a model and some time of its own. When Phonon
        cannot be loaded, FALLBACK_VOICE speaks: `Spoken.voice` says who did.
        """
        if voice in PHONON_VOICES:
            try:
                return self._speak_with_phonon(text, voice, write, timed=timed)
            except EngineError as error:
                log.warning("%s; %s speaks instead", error, FALLBACK_VOICE)
                voice = FALLBACK_VOICE
        return self._speak_with_kokoro(text, voice, write)

    def _speak_with_phonon(
        self, text: str, voice: str, write: "Callable[[NDArray[np.float32]], None]", *, timed: bool
    ) -> Spoken:
        with self._loading:
            model, clock = self._phonon, self._clock if timed else None
        from cpu_voice.phonon import spell

        return replace(speak(text, spell, model.with_voice(voice, clock), write), voice=voice)

    def _speak_with_kokoro(
        self, text: str, voice: str, write: "Callable[[NDArray[np.float32]], None]"
    ) -> Spoken:
        with self._loading:
            model = self._kokoro
            pronouncer = self._british if voice.startswith("b") else self._american

        def pronounce(sentence: "Sentence") -> "list[Sounded]":
            with self._pronouncing:
                return pronouncer.pronounce(sentence)

        return replace(speak(text, pronounce, model.with_voice(voice), write), voice=voice)


def _at_most(blocks: "Iterable[NDArray[np.float32]]", seconds: float) -> "list[NDArray[np.float32]]":
    kept, samples = [], 0
    for block in blocks:
        kept.append(block)
        samples += len(block)
        if samples > seconds * LISTENING_RATE:
            raise TooLongError(f"there is more than {seconds / 60:.0f} minutes of sound")
    return kept


def _watched(
    blocks: "Iterable[NDArray[np.float32]]", on_the_way: Callable[[], None]
) -> "Iterator[NDArray[np.float32]]":
    for block in blocks:
        on_the_way()
        yield block
