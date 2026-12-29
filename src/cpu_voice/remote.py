"""Asking a running server instead of loading the models. Every function gives None when there is no use in it."""

import base64
import http.client
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from cpu_voice.errors import NotAudioError, VoiceError

ADDRESS = "127.0.0.1"
FIND_SECONDS = 0.5
WAIT_SECONDS = 90.0
MOST_BYTES = 30_000_000


def transcribe(port: int, file: Path, expect: Sequence[str] = ()) -> dict[str, Any] | None:
    """The server's transcript of a file, or None: no server, or the file is too long for it."""
    if file.stat().st_size > MOST_BYTES or not is_there(port):
        return None
    try:
        wish = f"?{urlencode({'expect': ','.join(expect)})}" if expect else ""
        return _ask(port, f"/transcribe{wish}", file.read_bytes())
    except NotAudioError as error:  # the server knows no name
        raise NotAudioError(str(error).replace("this", file.name, 1)) from error


def speak(port: int, text: str, voice: str | None, *, timed: bool) -> tuple[dict[str, Any], bytes] | None:
    """The server's answer and WAV file for a text, or None: no server, or the text is too long for it.

    Without a voice the server speaks with its own default.
    """
    if not is_there(port):
        return None
    answer = _ask(port, "/speak", json.dumps({"text": text, "voice": voice, "timings": timed}).encode())
    return (answer, base64.b64decode(answer.pop("wav"))) if answer else None


def is_there(port: int) -> bool:
    """Whether cpu-voice itself listens there. Nobody's voice is sent to some other program."""
    connection = http.client.HTTPConnection(ADDRESS, port, timeout=FIND_SECONDS)
    try:
        connection.request("GET", "/health")
        state = json.loads(connection.getresponse().read(10_000))
        return isinstance(state, dict) and state.get("program") == "cpu-voice"
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        connection.close()


def _ask(port: int, path: str, body: bytes) -> dict[str, Any] | None:
    connection = http.client.HTTPConnection(ADDRESS, port, timeout=WAIT_SECONDS)
    try:
        connection.request("POST", path, body)
        response = connection.getresponse()
        answer = json.loads(response.read())
    except (OSError, http.client.HTTPException, ValueError):
        return None  # it was stopped half-way; the work can be done here
    finally:
        connection.close()
    if response.status == 200 and isinstance(answer, dict):
        return answer
    if response.status == 415:
        raise NotAudioError(answer["error"])
    if response.status == 422:
        raise VoiceError(answer["error"])
    return None
