"""When each word of a batch is really heard.

Kokoro says how long every phoneme lasts, but two things in that are off by habit: a word is heard about 50 ms
before the place it gives, and the silence of a comma is counted to the word before the comma. So the places are
moved, and wherever the sound itself falls silent between two words, the edges of that silence decide.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from cpu_voice.sound import silences, sounding_part

if TYPE_CHECKING:
    from numpy.typing import NDArray

EARLY_SECONDS = 0.05
SHORTEST_PAUSE_SECONDS = 0.08
"""Shorter silences also happen inside words, before a p, t or k."""
NEAR_SECONDS = 0.06


def word_times(
    sound: "NDArray[np.float32]",
    places: "NDArray[np.float64]",
    spans: Sequence[tuple[int, int, int]],
    rate: int,
) -> list[tuple[int, float, float]]:
    """Return number, start and end in seconds of every word that has a sound.

    `places[i]` is the sample at which the model says phoneme i begins, and `spans` holds for each word its number
    and the phonemes it begins and ends at.
    """
    spoken = [span for span in spans if span[2] > span[1]]
    if not spoken:
        return []
    begin, finish = (edge / rate for edge in sounding_part(sound, rate))
    starts = [begin] + [max(places[span[1]] / rate - EARLY_SECONDS, begin) for span in spoken[1:]]
    ends = [*starts[1:], finish]
    pauses = [(a / rate, b / rate) for a, b in silences(sound, rate, SHORTEST_PAUSE_SECONDS)]
    for place, (before, after) in enumerate(zip(spoken, spoken[1:], strict=False)):
        middle = (places[before[1]] + places[before[2]]) / 2 / rate - EARLY_SECONDS
        edge = starts[place + 1]
        latest = edge + (
            NEAR_SECONDS * 3 if after[1] - before[2] > 1 else NEAR_SECONDS
        )  # a mark between them
        earliest = middle if after[1] - before[2] > 1 else edge - NEAR_SECONDS
        between = [
            (a, b)
            for a, b in pauses
            if b > earliest and a < latest and a > starts[place] and b < ends[place + 1]
        ]
        if between:
            ends[place], starts[place + 1] = max(between, key=lambda pause: pause[1] - pause[0])
    return [
        (index, float(start), float(max(start, end)))
        for (index, _, _), start, end in zip(spoken, starts, ends, strict=True)
    ]
