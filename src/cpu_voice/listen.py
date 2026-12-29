"""Speech to text: cut the sound at pauses, let the engine hear each piece, put the words on one time line."""

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from cpu_voice.decode import RATE
from cpu_voice.pauses import FRAME_SECONDS, best_cut, has_speech, where_spoken
from cpu_voice.timing import TimedWord

if TYPE_CHECKING:
    from numpy.typing import NDArray

FRAME = int(RATE * FRAME_SECONDS)
LONGEST_SECONDS = 30.0
SHORTEST_SECONDS = 10.0
OWN_SIGN = re.compile(r"\s*<[^<>]+>\s*")


@dataclass(frozen=True)
class Token:
    """A part of a word as the engine hears it. A word begins with a space."""

    text: str
    start: float
    end: float


class Ears(Protocol):
    """What transcribing needs from the models."""

    def speech(self, sound: "NDArray[np.float32]") -> list[float]:
        """How likely each frame is speech. Called with whole frames, one block after the other."""

    def hear(self, sound: "NDArray[np.float32]") -> list[Token]:
        """The tokens in one piece of sound, times from the start of the piece."""


@dataclass(frozen=True)
class Transcript:
    """What was said. `text` is exactly the words joined by spaces."""

    text: str
    seconds: float
    words: list[TimedWord]


def transcribe(blocks: "Iterable[NDArray[np.float32]]", ears: Ears) -> Transcript:
    """Transcribe sound of any length. Never holds more than one piece, about half a minute, in memory."""
    words: list[TimedWord] = []
    samples = 0
    for sound, speech in _pieces(blocks, ears):
        if has_speech(speech):
            for word in _words(ears.hear(sound), len(sound) / RATE):
                start, end = where_spoken(speech, word.start, word.end)
                words.append(
                    TimedWord(word.word, round(samples / RATE + start, 3), round(samples / RATE + end, 3))
                )
        samples += len(sound)
    return Transcript(" ".join(word.word for word in words), round(samples / RATE, 3), words)


def _pieces(
    blocks: "Iterable[NDArray[np.float32]]", ears: Ears
) -> "Iterator[tuple[NDArray[np.float32], list[float]]]":
    """Cut the sound at pauses into pieces of at most LONGEST_SECONDS, each with its speech probabilities."""
    longest, earliest = int(LONGEST_SECONDS / FRAME_SECONDS), int(SHORTEST_SECONDS / FRAME_SECONDS)
    sound, speech = np.zeros(0, np.float32), list[float]()
    for block in blocks:
        sound = np.concatenate((sound, block))
        new = (len(sound) // FRAME - len(speech)) * FRAME
        if new:
            begin = len(speech) * FRAME
            speech += ears.speech(sound[begin : begin + new])
        while len(speech) >= longest:
            cut = best_cut(speech[:longest], earliest)
            yield sound[: cut * FRAME], speech[:cut]
            sound, speech = sound[cut * FRAME :], speech[cut:]
    if len(sound):
        rest = len(speech) * FRAME
        if rest < len(sound):  # the last frame is filled up with silence, for the detector only
            speech += ears.speech(np.pad(sound[rest:], (0, FRAME - (len(sound) - rest))))
        yield sound, speech


def _words(tokens: Sequence[Token], seconds: float) -> list[TimedWord]:
    """Join tokens into words. No word ends after the piece it is in.

    A sign of the model for itself, such as "<unk>", is not written: it was not said.
    """
    words: list[TimedWord] = []
    parts: list[Token] = []

    def finish() -> None:
        text = "".join(part.text for part in parts).strip()
        if text:
            start = min(parts[0].start, seconds)
            words.append(TimedWord(text, start, min(max(parts[-1].end, start), seconds)))
        parts.clear()

    for token in tokens:
        if OWN_SIGN.fullmatch(token.text):
            finish()
            continue
        if token.text.startswith(" "):
            finish()
        parts.append(token)
    finish()
    return words
