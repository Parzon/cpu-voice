"""Text to speech: read the text, let the voice say it batch by batch, and keep the time of every written word."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from cpu_voice.aligning import word_times
from cpu_voice.batches import Batch, Sounded, to_batches
from cpu_voice.errors import VoiceError
from cpu_voice.sentences import Sentence, to_sentences
from cpu_voice.sound import at_loudness, sounding_part
from cpu_voice.timing import TimedWord

if TYPE_CHECKING:
    from numpy.typing import NDArray

RATE = 24_000
LOUDNESS = -18.0
"""Between a podcast (-16) and a radio programme (-23), and what fits without squeezing the peaks."""
PAUSE_PARAGRAPH, PAUSE_SENTENCE, PAUSE_CLAUSE = 0.8, 0.42, 0.2
"""Silence between two batches. Kokoro itself leaves 0.5 s after a sentence; the margins make up the difference."""
MARGIN_SECONDS = 0.05
"""Kept before and after each batch, so that soft beginnings and endings are not cut off."""


@dataclass(frozen=True)
class Take:
    """One batch as sound. `places[i]` is the sample where sign i of the text begins; the last is where the last ends.

    None when nobody asked for times and the engine does not know them anyway.
    """

    sound: "NDArray[np.float32]"
    places: "NDArray[np.float64] | None"


class Mouth(Protocol):
    """What speaking needs from a voice model."""

    def say(self, text: str) -> Take:
        """Speak one batch, written as this engine reads it: in phonemes or in letters."""


@dataclass(frozen=True)
class Spoken:
    """How long it became, when each written word is said, and the words no English voice can read."""

    seconds: float
    words: list[TimedWord]
    unreadable: list[str]
    voice: str = ""
    """Who spoke. Filled in by the engines."""


def speak(
    text: str,
    pronounce: Callable[[Sentence], list[Sounded]],
    mouth: Mouth,
    write: "Callable[[NDArray[np.float32]], None]",
) -> Spoken:
    """Say a text of any length, handing the sound on piece by piece.

    The timed words are `text.split()`: each once, in order, as written. A word without a sound of its own, such as
    a lone dash, begins and ends where the word before it ended. There are none when the mouth gives no times.
    Raises VoiceError when there is nothing to say.
    """
    written = text.split()
    unreadable: list[str] = []
    times: dict[int, tuple[float, float]] = {}
    samples, pause = 0, 0.0
    for batch in to_batches(_sounded(text, pronounce, unreadable)):
        if not batch.has_sound:
            continue
        silence = np.zeros(int(pause * RATE), np.float32)
        sound, batch_times = _perform(batch, mouth)
        if len(silence):
            write(silence)
        write(sound)
        begin = (samples + len(silence)) / RATE
        times |= {index: (begin + start, begin + end) for index, start, end in batch_times}
        samples += len(silence) + len(sound)
        pause = _pause_after(batch)
    if not samples:
        raise VoiceError("there is nothing to say: the text has no word that an English voice can read")
    return Spoken(round(samples / RATE, 3), _in_order(written, times) if times else [], unreadable)


def _sounded(
    text: str, pronounce: Callable[[Sentence], list[Sounded]], unreadable: list[str]
) -> Iterator[tuple[list[Sounded], bool]]:
    written = text.split()
    for sentence in to_sentences(text):
        unreadable += [
            written[word.index]
            for word in sentence.words
            if not word.said and any(letter.isalnum() for letter in written[word.index])
        ]
        yield pronounce(sentence), sentence.ends_paragraph


def _perform(batch: Batch, mouth: Mouth) -> "tuple[NDArray[np.float32], list[tuple[int, float, float]]]":
    """Say one batch: the sound without the silence around it, and for each word its number, start and end."""
    take = mouth.say(batch.phonemes)
    begin, end = sounding_part(take.sound, RATE)
    margin = int(MARGIN_SECONDS * RATE)
    first, last = max(begin - margin, 0), min(end + margin, len(take.sound))
    sound = take.sound[first:last]
    times = (
        []
        if take.places is None
        else [
            (index, max(start - first / RATE, 0.0), max(end - first / RATE, 0.0))
            for index, start, end in word_times(take.sound, take.places, list(batch.spans()), RATE)
        ]
    )
    return at_loudness(sound, RATE, LOUDNESS), times


def _pause_after(batch: Batch) -> float:
    if batch.ends_paragraph:
        return PAUSE_PARAGRAPH
    return PAUSE_SENTENCE if batch.ends_sentence else PAUSE_CLAUSE


def _in_order(written: list[str], times: dict[int, tuple[float, float]]) -> list[TimedWord]:
    words, at = [], 0.0
    for index, word in enumerate(written):
        start, end = times.get(index, (at, at))
        start = max(start, at)
        at = max(start, end)
        words.append(TimedWord(word, round(start, 3), round(at, 3)))
    return words
