"""Command line entry point.

    cpu-voice transcribe FILE     what is said in a sound or video file, as JSON with the time of every word
    cpu-voice speak --out FILE.wav [--voice NAME] [--timings FILE.json]
                                  says the text on standard input; the timings hold every word of it
    cpu-voice serve [--port 9961] keeps the models in memory; the two commands above then use them
    cpu-voice fetch               download the models, once (1.1 GB)

Exit codes: 0 done, 1 it cannot be done (one sentence on standard error says why), 2 the file is not sound, 64 the
command line is wrong.
"""

import argparse
import json
import logging
import os
import signal
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import NoReturn

from cpu_voice import __version__, remote
from cpu_voice.errors import NotAudioError, VoiceError
from cpu_voice.files import write_whole
from cpu_voice.models import EVERYTHING, VOICES, default_voice, fetch, model_folder, open_from_web
from cpu_voice.phrases import to_phrases

THREADS = 8
PORT = 9961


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
    transcribe.add_argument(
        "--expect", default="", metavar="yes,no,...", help='likely phrases; "expected" then says which it was'
    )
    speak = commands.add_parser("speak", help="say the text on standard input")
    speak.add_argument("--out", type=Path, required=True, metavar="FILE.wav")
    speak.add_argument(
        "--voice", choices=VOICES, help="without it the server's, or $CPU_VOICE_DEFAULT, or zoey"
    )
    speak.add_argument("--timings", type=Path, metavar="FILE.json", help="write when each word is said")
    commands.add_parser("serve", help="keep the models in memory and answer on 127.0.0.1")
    commands.add_parser("fetch", help="download the models, once")
    for command in commands.choices.values():
        if command.prog.split()[-1] != "fetch":
            command.add_argument("--port", type=int, default=PORT, help="of the server, default %(default)s")
    return parser


# The engines take half a second to import, so each command that needs them does it itself, and only when no server
# answers.


def _transcribe(file: Path, wish: str, port: int, models: Path) -> int:
    if not file.is_file():
        raise VoiceError(f"there is no file {file}")
    try:
        expect = to_phrases(wish)
    except ValueError as error:
        raise VoiceError(str(error)) from error
    answer = remote.transcribe(port, file, expect)
    if answer is None:
        from cpu_voice.engines import Engines
        from cpu_voice.listen import to_json

        complaints: list[str] = []
        answer = to_json(Engines(models, _threads()).transcribe(file, complaints, expect=expect), expect)
    else:
        complaints = answer.pop("warnings", [])
    if complaints:
        print(
            f"{file.name} is damaged or cut off; this is what could be read ({complaints[0]})",
            file=sys.stderr,
        )
    print(json.dumps(answer, ensure_ascii=False))
    return 0


def _speak(text: str, out: Path, voice: str | None, timings: Path | None, port: int, models: Path) -> int:
    if not out.parent.is_dir():
        raise VoiceError(f"there is no folder {out.parent}")
    answer = remote.speak(port, text, voice, timed=timings is not None)
    if answer:
        spoken, wav = answer
        if timings:
            _write_timings(timings, spoken)
        write_whole(out, wav)
    else:
        from cpu_voice.engines import Engines
        from cpu_voice.sound import WavFile
        from cpu_voice.speak import RATE

        voice = voice or default_voice(os.environ)
        engines = Engines(models, _threads())
        with WavFile(out, RATE) as file:
            spoken = asdict(engines.speak(text, voice, file.write, timed=timings is not None))
            if timings:
                _write_timings(timings, spoken)
    if voice and spoken["voice"] != voice:
        print(f"the voice {voice} cannot be loaded, {spoken['voice']} spoke instead", file=sys.stderr)
    if unreadable := spoken["unreadable"]:
        some = " ".join(unreadable[:5])
        print(f"left out {len(unreadable)} words that no English voice can read: {some}", file=sys.stderr)
    return 0


def _write_timings(path: Path, spoken: dict[str, object]) -> None:
    """Called before the sound gets its name: whoever sees the sound can count on its timings."""
    content = {"seconds": spoken["seconds"], "words": spoken["words"]}
    write_whole(path, json.dumps(content, ensure_ascii=False).encode())


def _serve(port: int, models: Path) -> int:
    from cpu_voice.engines import Engines
    from cpu_voice.server import VoiceServer

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    voice = default_voice(os.environ)
    engines = Engines(models, _threads())
    engines.warm_up(voice)
    with VoiceServer(
        port, engines, voice
    ) as server:  # it answers only now, so whoever finds it finds it warm
        logging.info("ready on 127.0.0.1:%d", server.server_address[1])
        try:
            server.serve_forever()
        except SystemExit:
            logging.info("stopped")
    return 0


def _threads() -> int:
    return min(THREADS, os.cpu_count() or 1)


def _standard_input() -> str:
    try:
        return sys.stdin.buffer.read().decode("utf-8")
    except UnicodeDecodeError as error:
        raise VoiceError(f"the text on standard input is not UTF-8 ({error.reason})") from error


def _run(arguments: argparse.Namespace) -> int:
    models = model_folder(os.environ)
    match arguments.command:
        case "transcribe":
            return _transcribe(arguments.file, arguments.expect, arguments.port, models)
        case "speak":
            text = _standard_input()
            return _speak(text, arguments.out, arguments.voice, arguments.timings, arguments.port, models)
        case "serve":
            return _serve(arguments.port, models)
    count = fetch(models, EVERYTHING, lambda line: print(line, file=sys.stderr), open_from_web)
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
