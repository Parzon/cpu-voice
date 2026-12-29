"""The speaking engine Phonon: it reads letters, not phonemes, and does not say when it says what."""

import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import ptts

from cpu_voice.batches import Sounded
from cpu_voice.models import PHONON_VOICES
from cpu_voice.names import AS_LETTERS
from cpu_voice.sentences import Sentence
from cpu_voice.speak import RATE, Take

if TYPE_CHECKING:
    from cpu_voice.clock import Clock

THREADS = 4
"""More are not faster for one sentence."""
RESPELL = re.compile(rf"\b({'|'.join(map(re.escape, AS_LETTERS))})\b")


class PhononModel:
    """Phonon, loaded once and safe to share between threads. Reads only files it is given, never the network."""

    def __init__(self, folder: Path) -> None:
        ptts.set_num_threads(THREADS)
        # The reading rules here have spelled everything out, so its own must not read the words again.
        self._model = ptts.TTS(str(folder / "phonon"), device="cpu", quant="q8", lang="none")
        for voice, file in PHONON_VOICES.items():
            self._model.add_voice(voice, folder / "phonon-voices" / f"{file}.safetensors")

    def with_voice(self, voice: str, clock: "Clock | None") -> "PhononMouth":
        """A mouth with one of the voices. It gives times only when it has a clock."""
        return PhononMouth(self._model, voice, clock)


class PhononMouth:
    """Phonon with one voice."""

    def __init__(self, model: ptts.TTS, voice: str, clock: "Clock | None") -> None:
        self._model, self._voice, self._clock = model, voice, clock

    def say(self, text: str) -> Take:
        """Speak one batch of words."""
        sound = self._model.synth(text, voice=self._voice)
        places = None if self._clock is None else self._clock.places(sound, RATE, text)
        return Take(np.asarray(sound, np.float32), places)


def spell(sentence: Sentence) -> list[Sounded]:
    """The words of a sentence as Phonon should read them: names it would say wrong are written as they sound."""
    return [Sounded(word.index, _as_it_sounds(word.text)) for word in sentence.words]


def _as_it_sounds(text: str) -> str:
    return RESPELL.sub(lambda name: AS_LETTERS[name[0]], text).replace(
        "..", "."
    )  # "P.M." may end the sentence
