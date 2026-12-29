"""The warm server: the models stay in memory and short requests are answered at once.

    POST /transcribe   the bytes of a sound file       -> the same JSON as the command, and "warnings"
                       ?expect=yes,no,not+now          -> also "expected": the phrase that was said, or null
    POST /speak        {"text": "...", "voice": "..."} -> audio/wav, with X-Seconds and X-Voice
                       with "timings": true or false   -> {"seconds", "words", "unreadable", "voice", "wav": base64}
    GET /health        {"program": "cpu-voice", "version", "voices", "default_voice", "working"}

Only programs on this machine may ask. A web page may not: a request with an Origin or a foreign Host is refused.
"""

import base64
import json
import logging
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import parse_qs

import numpy as np

from cpu_voice import __version__
from cpu_voice.errors import NotAudioError, TooLongError, VoiceError
from cpu_voice.listen import Transcript, to_json
from cpu_voice.models import VOICES
from cpu_voice.phrases import to_phrases
from cpu_voice.sound import as_wav
from cpu_voice.speak import RATE, Spoken

if TYPE_CHECKING:
    from numpy.typing import NDArray

PROGRAM = "cpu-voice"
ADDRESS = "127.0.0.1"
MOST_SOUND_BYTES = 30_000_000
MOST_SOUND_SECONDS = 300
MOST_TEXT_BYTES = 20_000
MOST_CHARACTERS = 3_000
MOST_AT_ONCE = 2
QUEUE_SECONDS = 20.0
"""How long a request waits for its turn before it is told that all are busy."""
WORK_SECONDS = 60.0
CLIENT_SECONDS = 15.0
"""How long a caller may take to send, or to receive, the next bytes."""
log = logging.getLogger(__name__)


class Worker(Protocol):
    """What the server needs from the engines."""

    def transcribe(
        self,
        file: Path,
        complaints: list[str],
        most_seconds: float | None,
        on_the_way: Callable[[], None],
        expect: Sequence[str],
    ) -> Transcript:
        """See `Engines.transcribe`."""

    def speak(
        self, text: str, voice: str, write: "Callable[[NDArray[np.float32]], None]", *, timed: bool
    ) -> Spoken:
        """See `Engines.speak`."""


class _RefusedError(Exception):
    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status


class VoiceServer(ThreadingHTTPServer):
    """Answers on 127.0.0.1 only. Port 0 takes any free one, for tests."""

    daemon_threads = True

    def __init__(self, port: int, worker: Worker, voice: str) -> None:
        super().__init__((ADDRESS, port), _Handler)
        self.voice = voice
        self.worker = worker
        self.turns = threading.BoundedSemaphore(MOST_AT_ONCE)
        self.working = 0


class _Handler(BaseHTTPRequestHandler):
    server: VoiceServer
    timeout = CLIENT_SECONDS
    server_version = f"{PROGRAM}/{__version__}"
    sys_version = ""

    def do_GET(self) -> None:
        self._answer(self._health if self.path == "/health" else None, waits=False)

    def do_POST(self) -> None:
        self._answer(
            {"/transcribe": self._transcribe, "/speak": self._speak}.get(self.path.partition("?")[0]),
            waits=True,
        )

    def _answer(self, work: Callable[[], str] | None, *, waits: bool) -> None:
        """Check who asks, do the work, and turn every failure into a status and one sentence."""
        begin = time.monotonic()
        try:
            self._check_caller()
            if work is None:
                raise _RefusedError(404, "there is nothing here")
            done = self._in_turn(work) if waits else work()
        except _RefusedError as error:
            done = self._fail(error.status, str(error))
        except NotAudioError as error:
            done = self._fail(415, str(error))
        except TooLongError as error:
            done = self._fail(413, str(error))
        except VoiceError as error:
            done = self._fail(422, str(error))
        except (ConnectionError, TimeoutError) as error:
            self.close_connection = True
            done = f"the caller went away ({type(error).__name__})"
        except Exception:
            log.exception("%s failed", self.path[:40])
            done = self._fail(500, "something is wrong in cpu-voice; its log says what")
        if waits:
            log.info("%s: %s, %.2f s", self.path.partition("?")[0][:40], done, time.monotonic() - begin)

    def _check_caller(self) -> None:
        port = self.server.server_address[1]
        if self.headers.get("Host", "").lower() not in (f"{ADDRESS}:{port}", f"localhost:{port}"):
            raise _RefusedError(403, "this host name is not mine")
        if "Origin" in self.headers:
            raise _RefusedError(403, "web pages may not ask")

    def _in_turn(self, work: Callable[[], str]) -> str:
        if not self.server.turns.acquire(timeout=QUEUE_SECONDS):
            raise _RefusedError(503, "too many requests at once; try again")
        self.server.working += 1
        try:
            return work()
        finally:
            self.server.working -= 1
            self.server.turns.release()

    def _health(self) -> str:
        state = {
            "program": PROGRAM, "version": __version__, "voices": VOICES, "default_voice": self.server.voice,
            "working": self.server.working,
        }  # fmt: skip
        self._send_json(200, state)
        return "healthy"

    def _transcribe(self) -> str:
        expect = self._expected_phrases()
        length = self._length(MOST_SOUND_BYTES)
        complaints: list[str] = []
        with tempfile.NamedTemporaryFile(prefix="cpu-voice-") as file:  # ffmpeg must be able to jump in it
            while length and (block := self.rfile.read(min(length, 1 << 20))):
                length -= file.write(block)
            if length:
                raise ConnectionResetError("the caller stopped sending")
            file.flush()
            try:
                transcript = self.server.worker.transcribe(
                    Path(file.name), complaints, MOST_SOUND_SECONDS, _deadline(), expect
                )
            except NotAudioError as error:
                raise NotAudioError(str(error).replace(Path(file.name).name, "this")) from error
        self._send_json(200, {**to_json(transcript, expect), "warnings": complaints})
        return f"{transcript.seconds:.1f} s of sound"

    def _expected_phrases(self) -> list[str]:
        wish = parse_qs(self.path.partition("?")[2]).get("expect", [""])[0]
        try:
            return to_phrases(wish)
        except ValueError as error:
            raise _RefusedError(400, str(error)) from error

    def _speak(self) -> str:
        text, voice, timed = self._what_to_say(self.rfile.read(self._length(MOST_TEXT_BYTES)))
        pieces: list[NDArray[np.float32]] = []
        check = _deadline()

        def keep(piece: "NDArray[np.float32]") -> None:
            check()
            pieces.append(piece)

        spoken = self.server.worker.speak(text, voice, keep, timed=timed is True)
        wav = as_wav(np.concatenate(pieces), RATE)
        if timed is not None:
            self._send_json(200, {**asdict(spoken), "wav": base64.b64encode(wav).decode()})
        else:
            self._send(200, "audio/wav", wav, {"X-Seconds": f"{spoken.seconds:.3f}", "X-Voice": spoken.voice})
        return f"{len(text)} characters by {spoken.voice}, {spoken.seconds:.1f} s of sound"

    def _what_to_say(self, body: bytes) -> tuple[str, str, bool | None]:
        """The text, the voice, and "timings": whoever names it gets JSON, the others get the bare sound."""
        try:
            wish: Any = json.loads(body)
        except ValueError as error:
            raise _RefusedError(400, "the body is not JSON") from error
        if not isinstance(wish, dict) or not isinstance(wish.get("text"), str):
            raise _RefusedError(400, 'the body must look like {"text": "...", "voice": "..."}')
        voice = wish.get("voice") or self.server.voice
        if voice not in VOICES:
            raise _RefusedError(400, f"the voices are {', '.join(VOICES)}")
        if len(wish["text"]) > MOST_CHARACTERS:
            raise TooLongError(f"the text has more than {MOST_CHARACTERS} characters")
        return wish["text"], voice, wish["timings"] is True if "timings" in wish else None

    def _length(self, most: int) -> int:
        written = self.headers.get("Content-Length", "")
        if "Transfer-Encoding" in self.headers or not (written.isascii() and written.isdigit()):
            raise _RefusedError(411, "Content-Length is missing")
        if len(written) > 12 or int(written) > most:
            raise _RefusedError(413, f"the body is larger than {most // 1000} kB")
        return int(written)

    def _fail(self, status: int, reason: str) -> str:
        self.close_connection = True  # the body may not have been read
        self._send_json(status, {"error": reason})
        return f"{status} {reason}"

    def _send_json(self, status: int, content: dict[str, Any]) -> None:
        self._send(status, "application/json", json.dumps(content, ensure_ascii=False).encode(), {})

    def _send(self, status: int, kind: str, body: bytes, headers: dict[str, str]) -> None:
        try:
            self.send_response(status)
            for name, value in {"Content-Type": kind, "Content-Length": str(len(body)), **headers}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # nobody is there to be told

    def log_message(self, format: str, *args: Any) -> None:
        """Say nothing per request here; `_answer` writes one line with what matters."""


def _deadline() -> Callable[[], None]:
    end = time.monotonic() + WORK_SECONDS

    def check() -> None:
        if time.monotonic() > end:
            raise _RefusedError(503, f"this took more than {WORK_SECONDS:.0f} s and was stopped")

    return check
