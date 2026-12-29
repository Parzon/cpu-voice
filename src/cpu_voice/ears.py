"""The listening models: Parakeet writes down what is said, Silero says whether anybody speaks."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx_asr
import onnxruntime

from cpu_voice.english import may_be_written
from cpu_voice.expecting import choose, log_probabilities
from cpu_voice.listen import FRAME, RATE, Token
from cpu_voice.phrases import ways_to_write

if TYPE_CHECKING:
    from numpy.typing import NDArray

LOOK_BACK = 64
"""Silero wants the last samples of the frame before in front of every frame."""


class ListeningModels:
    """Both models, loaded once and safe to share between threads."""

    def __init__(self, folder: Path, threads: int) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")  # waiting threads sleep
        cpu = ["CPUExecutionProvider"]
        self.parakeet = onnx_asr.load_model(
            "nemo-conformer-tdt",
            folder / "parakeet",
            quantization="int8",
            sess_options=options,
            providers=cpu,
        )
        _keep_to_english(self.parakeet.asr)
        small = onnxruntime.SessionOptions()
        small.intra_op_num_threads = 1  # a frame is so little work that sharing it costs more than it saves
        self.silero = onnxruntime.InferenceSession(
            folder / "silero" / "silero_vad_16k_op15.onnx", small, providers=cpu
        )

    def for_one_recording(self) -> "ModelEars":
        """Fresh ears: Silero remembers what it heard."""
        return ModelEars(self)


def _keep_to_english(asr: Any) -> None:
    """Take the pieces that English does not have out of the choice, at every step of the decoder.

    onnx-asr has no setting for this, so its own step is wrapped; its version is pinned for that reason.
    """
    pieces: dict[int, str] = asr._vocab
    refused = np.array(
        [number != asr._blank_idx and not may_be_written(pieces[number]) for number in range(len(pieces))]
    )
    step = asr._decode

    def step_in_english(*arguments: Any) -> tuple[Any, int, Any]:
        scores, frames, state = step(*arguments)
        return np.where(refused, -np.inf, scores), frames, state

    asr._decode = step_in_english


class ModelEars:
    """The ears for one recording."""

    def __init__(self, models: ListeningModels) -> None:
        self._asr: Any = models.parakeet.asr
        self._silero = models.silero
        self._heard: tuple[Any, Any, Any] | None = None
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
        _, result = self._listen_to(sound)
        written = self._asr._decode_tokens(*result)
        return [
            Token(*token)
            for token in zip(written.tokens, written.timestamps, written.end_timestamps, strict=True)
        ]

    def _listen_to(self, sound: "NDArray[np.float32]") -> tuple[Any, Any]:
        """The frames Parakeet makes of a sound, and the pieces, places and ends it reads from them.

        Kept for the last sound: `which` and `hear` ask for the same one.
        """
        if self._heard is None or self._heard[0] is not sound:
            asr = self._asr
            frames, lengths = asr._encode(*asr._preprocessor(sound[None], np.array([len(sound)], np.int64)))
            self._heard = sound, frames[:, : lengths[0]], next(iter(asr._decoding(frames, lengths)))
        return self._heard[1:]

    def which(self, sound: "NDArray[np.float32]", phrases: Sequence[str]) -> str | None:
        """Which of the phrases was said, if the sound fits one nearly as well as what `hear` writes down."""
        asr = self._asr
        heard, result = self._listen_to(sound)
        if not heard.shape[1]:
            return None
        written = tuple(int(piece) for piece in result[0])
        numbers = {piece: number for number, piece in asr._vocab.items()}
        ways = [(phrase, pieces) for phrase in phrases for pieces in ways_to_write(phrase, numbers)]
        texts = [written, *(pieces for _, pieces in ways)]
        # The model answers with 8,000 chances for every moment and every beginning of a phrase. Only the columns of
        # pieces that occur are kept: all of them together took gigabytes for a word in half a minute of silence.
        occurring = sorted({asr._blank_idx, *(piece for pieces in texts for piece in pieces)})
        column = {piece: place for place, piece in enumerate(occurring)}

        def step(place: int, state: Any) -> tuple[Any, Any]:
            scores, first, second = asr._decoder_joint.run(
                ["outputs", "output_states_1", "output_states_2"],
                {
                    "encoder_outputs": heard.transpose(0, 2, 1),
                    "targets": [[occurring[place]]],
                    "target_length": [1],
                    "input_states_1": state[0],
                    "input_states_2": state[1],
                },
            )
            chances = scores.reshape(heard.shape[1], -1)[:, : asr._vocab_size]
            highest = chances.max(1, keepdims=True)
            total = highest + np.log(np.exp(chances - highest).sum(1, keepdims=True))
            return (chances[:, occurring] - total).astype(np.float64), (first, second)

        likely = log_probabilities(
            [tuple(column[piece] for piece in pieces) for pieces in texts],
            step,
            asr._create_state(),
            column[asr._blank_idx],
        )
        best: dict[str, float] = {}
        for (phrase, _), chance in zip(ways, likely[1:], strict=True):
            best[phrase] = max(chance, best.get(phrase, chance))
        return choose(likely[0], best)
