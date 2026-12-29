"""Where a long recording may be cut without cutting a word."""

from collections.abc import Sequence

FRAME_SECONDS = 0.032
"""One speech probability stands for this much sound."""
SPEECH = 0.5


def best_cut(speech: Sequence[float], earliest: int) -> int:
    """Return the frame to cut before: the middle of the longest pause from frame `earliest` on.

    `speech` holds one probability per frame. Of two equally long pauses the later one wins, which keeps pieces
    long. When somebody speaks without any pause, the frame that sounds least like speech is taken.
    """
    longest, middle, run = 0, 0, 0
    for index in range(earliest, len(speech)):
        run = run + 1 if speech[index] < SPEECH else 0
        if run and run >= longest:
            longest, middle = run, index - run // 2
    if longest:
        return max(middle, 1)
    return max(1, min(range(earliest, len(speech)), key=lambda index: speech[index]))


def has_speech(speech: Sequence[float], frames: int = 3) -> bool:
    """Whether somebody speaks: that many frames in a row. A click or a cough is shorter."""
    run = 0
    for probability in speech:
        run = run + 1 if probability >= SPEECH else 0
        if run >= frames:
            return True
    return False


def where_spoken(speech: Sequence[float], start: float, end: float) -> tuple[float, float]:
    """Take away the silence that a word was given at its start or end, in seconds.

    Parakeet often begins a word that follows a pause too early and lets the word before the pause last too long.
    A word in which no frame is speech keeps its times.
    """
    first, last = int(start / FRAME_SECONDS), min(int(end / FRAME_SECONDS), len(speech) - 1)
    spoken = [index for index in range(first, last + 1) if speech[index] >= SPEECH]
    if not spoken:
        return start, end
    if spoken[0] > first:
        start = spoken[0] * FRAME_SECONDS
    if spoken[-1] < last:
        end = (spoken[-1] + 1) * FRAME_SECONDS
    return start, end
