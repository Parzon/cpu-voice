"""The models put to work: one object that transcribes files and speaks texts, for the command and the server."""

import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from cpu_voice.decode import RATE as LISTENING_RATE
from cpu_voice.decode import decode
from cpu_voice.ears import ListeningModels
from cpu_voice.errors import TooLongError
from cpu_voice.listen import Transcript, transcribe
from cpu_voice.models import LISTENING, SPEAKING, VOICES, require
from cpu_voice.mouth import SpeakingModel
from cpu_voice.phonemes import Pronouncer
from cpu_voice.speak import Spoken, speak
from cpu_voice.spelling import Speller

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from cpu_voice.batches import Sounded
    from cpu_voice.sentences import Sentence


class Engines:
    """Loads each model when it is first needed and then keeps it. Safe to use from several threads."""

    def __init__(self, folder: Path, threads: int) -> None:
        self._folder = folder
        self._threads = threads
        self._loading = threading.RLock()
        self._pronouncing = threading.Lock()  # spaCy makes no promise about two threads

    @cached_property
    def _listening(self) -> ListeningModels:
        require(self._folder, LISTENING)
        return ListeningModels(self._folder, self._threads)

    @cached_property
    def _speaking(self) -> SpeakingModel:
        require(self._folder, SPEAKING)
        return SpeakingModel(self._folder, self._threads)

    @cached_property
    def _american(self) -> Pronouncer:
        return Pronouncer(Speller(self._folder / "spelling-us"), british=False)

    @cached_property
    def _british(self) -> Pronouncer:
        return Pronouncer(Speller(self._folder / "spelling-gb"), british=True)

    def warm_up(self) -> None:
        """Load everything the usual requests need, and use it once: the first run of a model is its slowest."""
        import numpy as np

        self.speak("Ready when you are.", VOICES[0], lambda _: None)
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

    def speak(self, text: str, voice: str, write: "Callable[[NDArray[np.float32]], None]") -> Spoken:
        """Say a text with one of VOICES. `write` gets the sound piece by piece and may raise to stop the work."""
        with self._loading:
            model = self._speaking
            pronouncer = self._british if voice.startswith("b") else self._american

        def pronounce(sentence: "Sentence") -> "list[Sounded]":
            with self._pronouncing:
                return pronouncer.pronounce(sentence)

        return speak(text, pronounce, model.with_voice(voice), write)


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
