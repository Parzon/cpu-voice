"""How a word that is in no dictionary is said: a very small model, run with nothing but numpy.

It is a BART with one encoder and one decoder layer (750,000 numbers), trained on the dictionary that Kokoro's own
phonemes come from. Running it here saves torch, and saves the usual choice for this, eSpeak, which is GPL.
"""

import json
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    type Matrix = NDArray[np.float32]

START, END, UNKNOWN = 1, 2, 3
LONGEST = 60
POSITION_OFFSET = 2


class Speller:
    """Writes phonemes for unknown words."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    @cached_property
    def _config(self) -> dict[str, str]:
        config: dict[str, str] = json.loads((self._folder / "config.json").read_text("utf-8"))
        return config

    @cached_property
    def _weights(self) -> "dict[str, Matrix]":
        raw = (self._folder / "model.safetensors").read_bytes()
        begin = 8 + int.from_bytes(raw[:8], "little")
        header = json.loads(raw[8:begin])
        header.pop("__metadata__", None)
        weights = {}
        for name, entry in header.items():
            first, last = entry["data_offsets"]
            weights[name.removeprefix("model.")] = np.frombuffer(
                raw[begin + first : begin + last], np.float32
            ).reshape(entry["shape"])
        return weights

    def phonemes(self, word: str) -> str:
        """The likeliest phonemes for a word. Letters the model does not know count as unknown, not as errors."""
        letters, sounds = self._config["grapheme_chars"], self._config["phoneme_chars"]
        known = [letters.index(letter, 4) if letter in letters[4:] else UNKNOWN for letter in word[:LONGEST]]
        heard = self._encode([START, *known, END])
        written = [START]
        while len(written) < LONGEST:
            following = int(self._decode(written, heard).argmax())
            if following == END:
                break
            written.append(following)
        return "".join(sounds[index] for index in written if 3 < index < len(sounds))

    def _encode(self, ids: list[int]) -> "Matrix":
        x = self._embed("encoder", ids)
        x = self._norm(
            "encoder.layers.0.self_attn_layer_norm", x + self._attend("encoder.layers.0.self_attn", x, x)
        )
        return self._feed_forward("encoder.layers.0", x)

    def _decode(self, ids: list[int], heard: "Matrix") -> "Matrix":
        layer = "decoder.layers.0"
        x = self._embed("decoder", ids)
        x = self._norm(
            f"{layer}.self_attn_layer_norm", x + self._attend(f"{layer}.self_attn", x, x, ahead=False)
        )
        x = self._norm(
            f"{layer}.encoder_attn_layer_norm", x + self._attend(f"{layer}.encoder_attn", x, heard)
        )
        x = self._feed_forward(layer, x)
        scores: Matrix = self._weights["shared.weight"] @ x[-1] + self._weights["final_logits_bias"][0]
        return scores

    def _embed(self, side: str, ids: list[int]) -> "Matrix":
        places = np.arange(len(ids)) + POSITION_OFFSET
        x = self._weights["shared.weight"][ids] + self._weights[f"{side}.embed_positions.weight"][places]
        return self._norm(f"{side}.layernorm_embedding", x)

    def _attend(self, name: str, x: "Matrix", to: "Matrix", *, ahead: bool = True) -> "Matrix":
        query, key, value = (
            self._linear(f"{name}.{part}_proj", y) for part, y in (("q", x), ("k", to), ("v", to))
        )
        scores = query @ key.T / np.sqrt(query.shape[1])
        if not ahead:
            scores = np.where(np.tri(len(scores), dtype=bool), scores, -np.inf)
        shares = np.exp(scores - scores.max(1, keepdims=True))
        return self._linear(f"{name}.out_proj", shares / shares.sum(1, keepdims=True) @ value)

    def _feed_forward(self, layer: str, x: "Matrix") -> "Matrix":
        return self._norm(
            f"{layer}.final_layer_norm",
            x + self._linear(f"{layer}.fc2", _gelu(self._linear(f"{layer}.fc1", x))),
        )

    def _linear(self, name: str, x: "Matrix") -> "Matrix":
        result: Matrix = x @ self._weights[f"{name}.weight"].T + self._weights[f"{name}.bias"]
        return result

    def _norm(self, name: str, x: "Matrix") -> "Matrix":
        scaled = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        result: Matrix = scaled * self._weights[f"{name}.weight"] + self._weights[f"{name}.bias"]
        return result


def _gelu(x: "Matrix") -> "Matrix":
    """The usual close formula; the exact one needs an error function numpy does not have."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
