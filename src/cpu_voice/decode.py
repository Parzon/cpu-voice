"""Any sound or video file as a stream of samples, through ffmpeg."""

import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final

import numpy as np

from cpu_voice.errors import NotAudioError, VoiceError

if TYPE_CHECKING:
    from numpy.typing import NDArray

RATE: Final = 16_000
BLOCK_SECONDS = 4


def decode(path: Path, complaints: list[str]) -> "Iterator[NDArray[np.float32]]":
    """Yield the first sound track as mono blocks at 16 kHz, a few seconds at a time.

    Silence is put where the track starts late or has a gap, so that times stay those of the file. Raises
    NotAudioError when nothing can be read at all. When only part of the file is readable, that part is given and
    ffmpeg's first complaint is added to `complaints`.
    """
    if not path.is_file():
        raise VoiceError(f"there is no file {path}")
    if not shutil.which("ffmpeg"):
        raise VoiceError("ffmpeg is not installed, and it is needed to read sound files")
    command = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-protocol_whitelist", "file", "-i", f"file:{path}",  # a playlist from outside must not reach the network
        "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1",
    ]  # fmt: skip
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        heard_anything = False
        try:
            assert process.stdout is not None
            while block := process.stdout.read(BLOCK_SECONDS * RATE * 2):
                heard_anything = True
                yield np.frombuffer(block[: len(block) // 2 * 2], dtype="<i2").astype(np.float32) / 32768
            code = process.wait()
        finally:
            process.kill()
            process.wait()
        complaint = _first_line(errors)
    if code and not heard_anything:
        raise NotAudioError(f"{path.name} is not a sound file, or is too damaged to read ({complaint})")
    if code or complaint:
        complaints.append(complaint or f"ffmpeg ended with code {code}")


def _first_line(errors: BinaryIO) -> str:
    errors.seek(0)
    lines = errors.read(4000).decode("utf-8", "replace").strip().splitlines()
    return lines[0].split("] ", 1)[-1][:200] if lines else ""
