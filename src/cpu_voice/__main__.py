"""Command line entry point.

    cpu-voice transcribe FILE     what is said in a sound or video file, as JSON with the time of every word
    cpu-voice fetch               download the models, once (1.1 GB)

Exit codes: 0 done, 1 it cannot be done (one sentence on standard error says why), 2 the file is not sound, 64 the
command line is wrong.
"""

import argparse
import json
import os
import signal
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import NoReturn

from cpu_voice import __version__
from cpu_voice.errors import NotAudioError, VoiceError
from cpu_voice.models import LISTENING, SPEAKING, fetch, model_folder, open_from_web, require

THREADS = 8


class _Parser(argparse.ArgumentParser):
    """argparse ends with 2 when the command line is wrong; here 2 already means "not a sound file"."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(64, f"{self.prog}: {message}\n")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="cpu-voice", description="Speech to text and text to speech on the CPU.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    transcribe = commands.add_parser("transcribe", help="what is said in a file, as JSON on standard output")
    transcribe.add_argument("file", type=Path, help="anything ffmpeg reads: m4a, mp3, wav, mp4, ...")
    commands.add_parser("fetch", help="download the models, once")
    return parser


def _transcribe(file: Path, models: Path) -> int:
    # The engines take half a second to import, so only the command that needs them pays for them.
    from cpu_voice.decode import decode
    from cpu_voice.ears import ModelEars
    from cpu_voice.listen import transcribe

    if not file.is_file():
        raise VoiceError(f"there is no file {file}")
    require(models, LISTENING)
    complaints: list[str] = []
    transcript = transcribe(decode(file, complaints), ModelEars(models, _threads()))
    if complaints:
        print(
            f"{file.name} is damaged or cut off; this is what could be read ({complaints[0]})",
            file=sys.stderr,
        )
    print(json.dumps(asdict(transcript), ensure_ascii=False))
    return 0


def _threads() -> int:
    return min(THREADS, os.cpu_count() or 1)


def _run(arguments: argparse.Namespace) -> int:
    models = model_folder(os.environ)
    if arguments.command == "transcribe":
        return _transcribe(arguments.file, models)
    count = fetch(models, (*LISTENING, *SPEAKING), lambda line: print(line, file=sys.stderr), open_from_web)
    print(f"{count} files fetched, all models are in {models}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments, run the command, return the exit code."""
    arguments = _parser().parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that unfinished files are removed
    try:
        return _run(arguments)
    except NotAudioError as error:
        print(error, file=sys.stderr)
        return 2
    except (VoiceError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
