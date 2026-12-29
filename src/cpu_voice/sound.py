"""Work on samples: how loud it is, where the silence ends, and a WAV file that is whole or not there."""

import os
import wave
from io import BytesIO
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Self

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    type Sound = NDArray[np.float32]

SILENT_BELOW = 0.006
"""-44 dB: below this Kokoro is only making the noise of its silence."""
WINDOW_SECONDS = 0.005
HIGHEST_PEAK = 0.89


def sounding_part(sound: "Sound", rate: int) -> tuple[int, int]:
    """Return where the sound begins and ends, without the silence around it. (0, 0) when all is silent."""
    window = int(WINDOW_SECONDS * rate)
    loud = np.flatnonzero(_is_loud(sound, window))
    return (int(loud[0]) * window, int(loud[-1] + 1) * window) if len(loud) else (0, 0)


def silences(sound: "Sound", rate: int, shortest_seconds: float) -> list[tuple[int, int]]:
    """Return where silences of at least that length begin and end, leaving out those at the beginning and the end."""
    window = int(WINDOW_SECONDS * rate)
    changes = np.flatnonzero(np.diff(_is_loud(sound, window).astype(np.int8))) + 1
    loud_first = changes[1:] if len(changes) and not _is_loud(sound, window)[0] else changes
    return [
        (int(begin) * window, int(end) * window)
        for begin, end in zip(loud_first[::2], loud_first[1::2], strict=False)
        if (end - begin) * window >= shortest_seconds * rate
    ]


def _is_loud(sound: "Sound", window: int) -> "NDArray[np.bool_]":
    whole = len(sound) // window * window
    loud: NDArray[np.bool_] = np.abs(sound[:whole]).reshape(-1, window).max(1) > SILENT_BELOW
    return loud


def loudness(sound: "Sound", rate: int) -> float:
    """Loudness as people hear it, in LUFS (ITU-R BS.1770, one channel). Minus infinity for silence."""
    spectrum = np.fft.rfft(sound)
    s = 2j * np.pi * np.fft.rfftfreq(len(sound), 1 / rate)
    heard = np.fft.irfft(spectrum * np.abs(_head(s) * _low_cut(s)), len(sound))
    block, step = int(0.4 * rate), int(0.1 * rate)
    power = np.concatenate(([0.0], np.cumsum(heard**2)))
    starts = np.arange(0, max(len(sound) - block, 0) + 1, step)
    ends = np.minimum(starts + block, len(sound))
    blocks = (power[ends] - power[starts]) / block
    blocks = blocks[blocks > _power(-70)]
    if not len(blocks):
        return float("-inf")
    return _lufs(blocks[blocks > blocks.mean() / 10].mean())


def _head(s: "NDArray[np.complex128]") -> "NDArray[np.complex128]":
    """The head in front of the ear lifts high tones by 4 dB."""
    w, q, gain = 2 * np.pi * 1681.97, 0.7072, 10 ** (4 / 20)
    result: NDArray[np.complex128] = (gain * s**2 + gain**0.5 * w / q * s + w**2) / (s**2 + w / q * s + w**2)
    return result


def _low_cut(s: "NDArray[np.complex128]") -> "NDArray[np.complex128]":
    """Very low tones are hardly heard."""
    w, q = 2 * np.pi * 38.14, 0.5003
    result: NDArray[np.complex128] = s**2 / (s**2 + w / q * s + w**2)
    return result


def _power(lufs: float) -> float:
    return float(10 ** ((lufs + 0.691) / 10))


def _lufs(power: float) -> float:
    return float(-0.691 + 10 * np.log10(power))


def at_loudness(sound: "Sound", rate: int, target: float) -> "Sound":
    """The same sound at the target loudness, or a little below it when a peak would otherwise be cut off."""
    now = loudness(sound, rate)
    if now == float("-inf"):
        return sound
    gain = min(10 ** ((target - now) / 20), HIGHEST_PEAK / float(np.abs(sound).max()))
    return sound * np.float32(gain)


def as_wav(sound: "Sound", rate: int) -> bytes:
    """A whole WAV file in memory."""
    content = BytesIO()
    with wave.open(content, "wb") as file:
        _describe(file, rate)
        file.writeframes(_as_16_bit(sound))
    return content.getvalue()


def _describe(file: wave.Wave_write, rate: int) -> None:
    file.setnchannels(1)
    file.setsampwidth(2)
    file.setframerate(rate)


def _as_16_bit(sound: "Sound") -> bytes:
    return (np.clip(sound, -1, 1) * 32767).round().astype("<i2").tobytes()


class WavFile:
    """Writes 16-bit mono sound piece by piece. The file appears under its name only when all of it is on the disk."""

    def __init__(self, path: Path, rate: int) -> None:
        self._path = path
        self._part = path.with_name(f".{path.name}.{os.getpid()}.part")
        self._file = self._part.open("wb")
        self._wave = wave.open(self._file, "wb")  # noqa: SIM115 - this class is the context manager
        _describe(self._wave, rate)

    def write(self, sound: "Sound") -> None:
        self._wave.writeframes(_as_16_bit(sound))

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._wave.close()
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        if kind is None:
            self._part.replace(self._path)
        else:
            self._part.unlink()
