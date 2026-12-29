"""The speaking model: Kokoro turns phonemes into sound and says how long each one lasts."""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnxruntime

from cpu_voice.speak import Take

if TYPE_CHECKING:
    from numpy.typing import NDArray

LONGEST = 510


class ModelMouth:
    """Kokoro with one voice."""

    def __init__(self, folder: Path, voice: str, threads: int) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        kokoro = folder / "kokoro"
        self._session = onnxruntime.InferenceSession(
            kokoro / "model.onnx", options, providers=["CPUExecutionProvider"]
        )
        self._numbers: dict[str, int] = json.loads((kokoro / "tokenizer.json").read_text("utf-8"))["model"][
            "vocab"
        ]
        self._styles: NDArray[np.float32] = np.fromfile(kokoro / f"{voice}.bin", np.float32).reshape(
            -1, 1, 256
        )

    def say(self, phonemes: str) -> Take:
        """Speak one batch. A phoneme Kokoro does not know is passed over and lasts no time."""
        phonemes = phonemes[:LONGEST]
        known = [self._numbers.get(phoneme) for phoneme in phonemes]
        tokens = [number for number in known if number is not None]
        sound, lengths = self._session.run(
            ["waveform", "durations"],
            {
                "input_ids": np.array([[0, *tokens, 0]], np.int64),
                "style": self._styles[min(len(tokens), len(self._styles)) - 1],
                "speed": np.ones(1, np.float32),
            },
        )
        frames = np.concatenate(([0.0], np.cumsum(lengths[0])))
        sound = sound[0]
        per_frame = len(sound) / frames[-1]
        spoken = np.array([number is not None for number in known], np.int64)
        first = 1 + np.concatenate(([0], np.cumsum(spoken)))  # the first token is a mark for the beginning
        return Take(sound, frames[first] * per_frame)
