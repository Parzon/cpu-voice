"""The shape both directions share: a word and when it is spoken."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TimedWord:
    """A word as written, with its start and end in seconds from the beginning of the sound."""

    word: str
    start: float
    end: float
