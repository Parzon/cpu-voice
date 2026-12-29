"""The listening models: Parakeet writes down what is said, Silero says whether anybody speaks."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnx_asr
import onnxruntime

from cpu_voice.listen import FRAME, RATE, Token

if TYPE_CHECKING:
    from numpy.typing import NDArray

LOOK_BACK = 64
"""Silero wants the last samples of the frame before in front of every frame."""


class ListeningModels:
    """Both models, loaded once and safe to share between threads."""

    def __init__(self, folder: Path, threads: int) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        cpu = ["CPUExecutionProvider"]
        self.parakeet = onnx_asr.load_model(
            "nemo-conformer-tdt",
            folder / "parakeet",
            quantization="int8",
            sess_options=options,
            providers=cpu,
        ).with_timestamps()
        small = onnxruntime.SessionOptions()
        small.intra_op_num_threads = 1  # a frame is so little work that sharing it costs more than it saves
        self.silero = onnxruntime.InferenceSession(
            folder / "silero" / "silero_vad_16k_op15.onnx", small, providers=cpu
        )

    def for_one_recording(self) -> "ModelEars":
        """Fresh ears: Silero remembers what it heard."""
        return ModelEars(self)


class ModelEars:
    """The ears for one recording."""

    def __init__(self, models: ListeningModels) -> None:
        self._parakeet, self._silero = models.parakeet, models.silero
        self._memory = np.zeros((2, 1, 128), np.float32)
        self._last = np.zeros(LOOK_BACK, np.float32)

    def speech(self, sound: "NDArray[np.float32]") -> list[float]:
        """How likely each frame of 32 ms is speech."""
        probabilities = []
        rate = np.array(RATE, np.int64)
        for frame in sound.reshape(-1, FRAME):
            heard = np.concatenate((self._last, frame))[None]
            result, self._memory = self._silero.run(
                ["output", "stateN"], {"input": heard, "state": self._memory, "sr": rate}
            )
            probabilities.append(float(result[0, 0]))
            self._last = frame[-LOOK_BACK:]
        return probabilities

    def hear(self, sound: "NDArray[np.float32]") -> list[Token]:
        """What Parakeet writes down for one piece, token by token."""
        result = self._parakeet.recognize(sound, sample_rate=RATE)
        assert (
            result.tokens is not None and result.timestamps is not None and result.end_timestamps is not None
        )
        return [
            Token(*token)
            for token in zip(result.tokens, result.timestamps, result.end_timestamps, strict=True)
        ]
