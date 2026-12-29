"""When each letter of a known text is heard, for a voice that does not say so itself.

A small model that writes letters (wav2vec2) gives every 20 ms a chance for every letter. The text is known, so the
question is only on which way through time its letters fit best.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnxruntime

if TYPE_CHECKING:
    from numpy.typing import NDArray

RATE = 16_000
FRAME_SECONDS = 0.02
LATE_SECONDS = 0.015
"""The model is sure of a letter this much after it begins, measured against Kokoro's own times."""
BETWEEN_WORDS = "|"
NOTHING = "<pad>"


def letter_frames(chances: "NDArray[np.float32]", letters: Sequence[int], nothing: int) -> list[int]:
    """The frame at which each letter begins, on the best way through time.

    `chances[t, l]` is the logarithm of the chance of letter l in frame t. Between two letters there may be frames of
    `nothing`, and between two equal letters there must be. When there are fewer frames than letters, the letters are
    spread evenly.
    """
    frames = len(chances)
    path = np.full(2 * len(letters) + 1, nothing)
    path[1::2] = letters
    if not letters or frames < len(letters) + sum(a == b for a, b in zip(letters, letters[1:], strict=False)):
        return [place * frames // max(len(letters), 1) for place in range(len(letters))]
    may_skip = np.zeros(len(path), bool)
    may_skip[3::2] = path[3::2] != path[1:-2:2]
    impossible = -np.inf
    best = np.full(len(path), impossible)
    best[:2] = chances[0, path[:2]]
    came = np.zeros((frames, len(path)), np.int8)
    for frame in range(1, frames):
        one_back = np.concatenate(([impossible], best[:-1]))
        two_back = np.where(may_skip, np.concatenate(([impossible, impossible], best[:-2])), impossible)
        ways = np.stack((best, one_back, two_back))
        came[frame] = ways.argmax(0)
        best = ways.max(0) + chances[frame, path]
    place = len(path) - 1 if best[-1] >= best[-2] else len(path) - 2
    begins = [0] * len(letters)
    for frame in range(frames - 1, -1, -1):
        if place % 2:
            begins[place // 2] = frame
        place -= int(came[frame, place])
    return begins


class Clock:
    """Finds the letters of a text in its sound."""

    def __init__(self, folder: Path, threads: int) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.enable_mem_pattern = options.enable_cpu_mem_arena = False  # rarely used: give the memory back
        self._session = onnxruntime.InferenceSession(
            folder / "clock" / "model_int8.onnx", options, providers=["CPUExecutionProvider"]
        )
        self._numbers: dict[str, int] = json.loads((folder / "clock" / "vocab.json").read_text("utf-8"))

    def places(self, sound: "NDArray[np.float32]", rate: int, text: str) -> "NDArray[np.float64]":
        """For each character of the text the sample at which it begins, and last the end of the sound.

        A character that is no letter, such as a comma, begins where the next letter does.
        """
        characters = [BETWEEN_WORDS if letter == " " else letter for letter in text.upper()]
        spoken = [place for place, letter in enumerate(characters) if letter in self._numbers]
        heard = _at_rate(sound, rate, RATE)
        heard = (heard - heard.mean()) / (heard.std() + 1e-7)
        (scores,) = self._session.run(None, {self._session.get_inputs()[0].name: heard[None]})
        chances = scores[0] - np.logaddexp.reduce(scores[0], axis=1, keepdims=True)
        frames = letter_frames(
            chances, [self._numbers[characters[place]] for place in spoken], self._numbers[NOTHING]
        )
        places = np.full(len(text) + 1, float(len(sound)))
        for place, frame in zip(spoken, frames, strict=True):
            places[place] = max(frame * FRAME_SECONDS - LATE_SECONDS, 0.0) * rate
        return np.minimum.accumulate(places[::-1])[::-1]


def _at_rate(sound: "NDArray[np.float32]", rate: int, wanted: int) -> "NDArray[np.float32]":
    length = len(sound) * wanted // rate
    spectrum = np.fft.rfft(sound)[: length // 2 + 1]
    result: NDArray[np.float32] = np.fft.irfft(spectrum, length).astype(np.float32)
    return result
