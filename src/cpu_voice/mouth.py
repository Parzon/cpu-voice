"""The speaking engine Kokoro: it turns phonemes into sound and says how long each one lasts."""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnxruntime

from cpu_voice.speak import RATE, Take

if TYPE_CHECKING:
    from numpy.typing import NDArray

LONGEST = 510
LATE_SECONDS = 0.05
"""A phoneme is heard this much before the place Kokoro gives for it."""


class SpeakingModel:
    """Kokoro, loaded once and safe to share between threads."""

    def __init__(self, folder: Path, threads: int) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")  # waiting threads sleep
        options.enable_mem_pattern = False  # or it keeps memory for every length of text it ever met
        self._folder = folder / "kokoro"
        self._session = onnxruntime.InferenceSession(
            self._folder / "model.onnx", options, providers=["CPUExecutionProvider"]
        )
        tokenizer = json.loads((self._folder / "tokenizer.json").read_text("utf-8"))
        self._numbers: dict[str, int] = tokenizer["model"]["vocab"]

    def with_voice(self, voice: str) -> "ModelMouth":
        """A mouth with one of the voices."""
        styles = np.fromfile(self._folder / f"{voice}.bin", np.float32).reshape(-1, 1, 256)
        return ModelMouth(self, styles)

    def say(self, phonemes: str, styles: "NDArray[np.float32]") -> Take:
        """Speak one batch. A phoneme Kokoro does not know is passed over and lasts no time."""
        phonemes = phonemes[:LONGEST]
        known = [self._numbers.get(phoneme) for phoneme in phonemes]
        tokens = [number for number in known if number is not None]
        waves, lengths = self._session.run(
            ["waveform", "durations"],
            {
                "input_ids": np.array([[0, *tokens, 0]], np.int64),
                "style": styles[min(len(tokens), len(styles)) - 1],
                "speed": np.ones(1, np.float32),
            },
        )
        sound = waves[0]
        frames = np.concatenate(([0.0], np.cumsum(lengths[0])))
        spoken = np.array([number is not None for number in known], np.int64)
        first = 1 + np.concatenate(([0], np.cumsum(spoken)))  # the first token is a mark for the beginning
        places = frames[first] * len(sound) / frames[-1]
        return Take(sound, np.maximum(places - LATE_SECONDS * RATE, 0.0))


class ModelMouth:
    """Kokoro with one voice."""

    def __init__(self, model: SpeakingModel, styles: "NDArray[np.float32]") -> None:
        self._model, self._styles = model, styles

    def say(self, phonemes: str) -> Take:
        """Speak one batch."""
        return self._model.say(phonemes, self._styles)
