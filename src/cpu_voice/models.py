"""The model files: which ones, exactly which version, where they are, and how they get there.

Nothing else in this program uses the network, and only the command `cpu-voice fetch` calls `fetch`.
"""

import hashlib
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from cpu_voice.errors import VoiceError

DEFAULT_FOLDER = "~/local-ai/models-cpu/cpu-voice"
VOICES = ("af_heart", "af_bella", "am_michael", "bf_emma", "bm_george")
BLOCK_BYTES = 1 << 20
TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class ModelFile:
    """One file: its place under the model folder, its address on Hugging Face, and its fingerprint."""

    path: str
    source: str
    sha256: str


def _files(folder: str, source: str, *files: tuple[str, str]) -> tuple[ModelFile, ...]:
    return tuple(
        ModelFile(f"{folder}/{Path(name).name}", f"{source}/{name}", digest) for name, digest in files
    )


LISTENING = (
    *_files(
        "parakeet",
        "istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/14bad591109f9512ad41f964d38c55b3c5d4a67e",
        ("config.json", "eaab520009b972fb278a2ecdadb80661031aac7d14cda8b23b6a89eefe1ddd1c"),
        ("vocab.txt", "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
        ("encoder-model.int8.onnx", "9aae7296cc0207f48dab8f983a8a359ec21cf7bdc224d0e70af1a817681cc441"),
        ("decoder_joint-model.int8.onnx", "4a4a463225c6fb65618ce2d26b4a38e825a372a170b7dcbc1cd23a3e6d6dc5b0"),
    ),
    *_files(
        "silero",
        "istupakov/silero-vad-onnx/resolve/4eb445749f1adca3812a6a971e870c7d344d733d",
        ("silero_vad_16k_op15.onnx", "59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b"),
    ),
)
SPEAKING = (
    *_files(
        "kokoro",
        "onnx-community/Kokoro-82M-v1.0-ONNX-timestamped/resolve/dd4401a9add81ac692d20e240d22ec9dda82cc29",
        ("tokenizer.json", "77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34"),
        ("onnx/model.onnx", "651ea8291843a92276a4a003581a215cb07d15e47dde6fcfb1b768f9a1682054"),
        ("voices/af_heart.bin", "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b"),
        ("voices/af_bella.bin", "f69d836209b78eb8c66e75e3cda491e26ea838a3674257e9d4e5703cbaf55c8b"),
        ("voices/am_michael.bin", "1d1f21dd8da39c30705cd4c75d039d265e9bc4a2a93ed09bc9e1b1225eb95ba1"),
        ("voices/bf_emma.bin", "669fe0647f9dd04fcab92f1439a40eeb4c8b4ab1f82e4996fe3d918ce4a63b73"),
        ("voices/bm_george.bin", "c4b235a4c1f2cd3b939fed08b899ce9385638b763f7b73a59616c4fc9bd6c9bc"),
    ),
    *_files(
        "spelling-us",
        "PeterReid/graphemes_to_phonemes_en_us/resolve/a5631b285d18d59483c32c0c3379cb9fac924f4b",
        ("config.json", "8deb3537fb29c63cd9f20d75515ae06e4c92f1b6db0703a2d45bca95b33a53a4"),
        ("model.safetensors", "dc4a02e62d4fcb4bb4097ecf00db89b8e1a12a549a52ab6adfbba220b80a55c5"),
    ),
    *_files(
        "spelling-gb",
        "PeterReid/graphemes_to_phonemes_en_gb/resolve/d8357d5067fa26a5c34134d6bbcf4bbf000c0ac8",
        ("config.json", "e4f248e6af0cfb6cb54aea6ff0168d16b6f3cdabed438c487cde4ab0815d1bac"),
        ("model.safetensors", "4994f474bb6f4584076a4e98189caaec11aa3f773a0d82d5bc263a03dd07e703"),
    ),
)

type OpenUrl = Callable[[str, int], tuple[BinaryIO, int]]
"""Opens an address from a byte on; gives the stream and the byte it really begins at."""


def model_folder(environment: "os._Environ[str] | dict[str, str]") -> Path:
    """Where the models are: $CPU_VOICE_MODELS, or the folder all CPU models share on this machine."""
    return Path(environment.get("CPU_VOICE_MODELS") or DEFAULT_FOLDER).expanduser()


def require(folder: Path, files: Iterable[ModelFile]) -> None:
    """Raise VoiceError when a file is missing. Only `fetch` reads whole files to check them: that takes seconds."""
    missing = [file.path for file in files if not (folder / file.path).is_file()]
    if missing:
        raise VoiceError(f"{len(missing)} model files are missing in {folder}: run `cpu-voice fetch` once")


def fetch(folder: Path, files: Sequence[ModelFile], say: Callable[[str], None], open_url: OpenUrl) -> int:
    """Download what is missing or damaged and return how many files that was.

    A file appears under its own name only when it is whole and has the right fingerprint. A download that was cut
    off continues where it stopped.
    """
    fetched = 0
    for file in files:
        place = folder / file.path
        if place.is_file() and _sha256(place) == file.sha256:
            continue
        say(f"fetching {file.path}")
        place.parent.mkdir(parents=True, exist_ok=True)
        part = place.with_name(place.name + ".part")
        _download(file.source, part, open_url)
        if _sha256(part) != file.sha256:
            part.unlink()
            raise VoiceError(
                f"{file.path} arrived damaged or was changed at its source; run the command again"
            )
        part.replace(place)
        fetched += 1
    return fetched


def _download(source: str, part: Path, open_url: OpenUrl) -> None:
    have = part.stat().st_size if part.exists() else 0
    try:
        stream, begins_at = open_url(f"https://huggingface.co/{source}", have)
        with closing(stream), part.open("ab" if begins_at else "wb") as out:
            while block := stream.read(BLOCK_BYTES):
                out.write(block)
            out.flush()
            os.fsync(out.fileno())
    except OSError as error:
        raise VoiceError(f"could not download {part.name.removesuffix('.part')}: {error}") from error


def open_from_web(address: str, start: int) -> tuple[BinaryIO, int]:
    """Open an address, asking for the bytes from `start` on. A server that does not do this sends everything."""
    request = urllib.request.Request(address, headers={"User-Agent": "cpu-voice"})  # noqa: S310 - always https
    if start:
        request.add_header("Range", f"bytes={start}-")
    try:
        answer = urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)  # noqa: S310
    except urllib.error.HTTPError as error:
        if (
            error.code != 416
        ):  # nothing left after `start`: the part is whole already, or too long; begin again
            raise
        return open_from_web(address, 0)
    return answer, start if answer.status == 206 else 0


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
