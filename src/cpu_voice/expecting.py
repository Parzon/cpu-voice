"""When a question is open, a few answers are likely: which of them was said, if any?

A short word is easily written wrong although the sound fits "no" almost as well as the "Yeah." that was written.
So every likely phrase gets the probability that the model gives it for this very sound, and the best one counts
when it is not much less probable than what was written. Nothing is decided by how the words look.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from cpu_voice.phrases import Pieces

if TYPE_CHECKING:
    from numpy.typing import NDArray

MARGIN = 2.0
"""How much less likely than the written text a phrase may be: a factor of 7, as a logarithm. Measured: see 0004."""

type Step[State] = Callable[[int, State], tuple[NDArray[np.float64], State]]
"""After this piece and in this state: the log probability of every next piece at every moment, and the new state."""


def log_probabilities[State](
    texts: Sequence[Pieces], step: "Step[State]", start: State, blank: int
) -> list[float]:
    """How likely each text is for one sound, on its best way through time.

    Texts that begin alike share the work. `best[t]` is the best way to have said the pieces so far by moment t.
    """
    known: dict[Pieces, tuple[NDArray[np.float64], NDArray[np.float64], State]] = {}

    def said(pieces: Pieces) -> "tuple[NDArray[np.float64], NDArray[np.float64], State]":
        if pieces in known:
            return known[pieces]
        if not pieces:
            following, state = step(blank, start)
            best = _waiting(following[:, blank])
        else:
            before, chances, state = said(pieces[:-1])
            following, state = step(pieces[-1], state)
            waiting = _waiting(following[:, blank])
            arrived = np.maximum.accumulate(before[:-1] + chances[:, pieces[-1]] - waiting[:-1])
            best = waiting + np.append(arrived, arrived[-1])
        known[pieces] = best, following, state
        return known[pieces]

    return [float(said(pieces)[0][-1]) for pieces in texts]


def _waiting(silence: "NDArray[np.float64]") -> "NDArray[np.float64]":
    return np.concatenate(([0.0], np.cumsum(silence)))


def choose(written: float, phrases: dict[str, float]) -> str | None:
    """The most likely phrase, or None when what was written is clearly likelier."""
    best = max(phrases, key=lambda phrase: phrases[phrase], default=None)
    return best if best is not None and written - phrases[best] <= MARGIN else None
