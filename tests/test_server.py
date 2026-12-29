"""The server over real HTTP with a made-up worker, and the command line using it."""

import http.client
import io
import json
import sys
import threading
import time
import wave

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("onnx_asr")

from cpu_voice import remote, server  # noqa: E402
from cpu_voice.__main__ import main  # noqa: E402
from cpu_voice.errors import NotAudioError, TooLongError, VoiceError  # noqa: E402
from cpu_voice.listen import Transcript  # noqa: E402
from cpu_voice.speak import Spoken  # noqa: E402
from cpu_voice.timing import TimedWord  # noqa: E402


class Worker:
    """Hears the bytes of the file as its words, and says each character as 100 samples."""

    def __init__(self):
        self.files, self.together, self.most_together, self.lock = [], 0, 0, threading.Lock()

    def transcribe(self, file, complaints, most_seconds, on_the_way, expect):
        self.expect = expect
        self.files.append(file)
        content = file.read_bytes().decode()
        if content == "not sound":
            raise NotAudioError(f"{file.name} is not a sound file")
        if content == "an hour":
            raise TooLongError("there is more than 5 minutes of sound")
        if content == "explode":
            raise RuntimeError("secret details")
        with self.lock:
            self.together += 1
            self.most_together = max(self.most_together, self.together)
        if content == "slow":
            time.sleep(0.2)
        with self.lock:
            self.together -= 1
        if content == "cut off":
            complaints.append("partial file")
        return Transcript(content, 1.5, [TimedWord(content, 0.1, 0.4)], "no" if "no" in expect else None)

    def speak(self, text, voice, write, *, timed):
        if not text.strip():
            raise VoiceError("there is nothing to say")
        for _ in text:
            write(np.full(100, 0.25 if voice == "af_heart" else 0.5, np.float32))
        words = [TimedWord(word, 0.0, 0.1) for word in text.split()] if timed else []
        return Spoken(len(text) / 240, words, [], voice)


@pytest.fixture
def worker():
    return Worker()


@pytest.fixture
def port(worker):
    with server.VoiceServer(0, worker, "af_heart") as running:
        thread = threading.Thread(target=running.serve_forever, args=(0.01,))
        thread.start()
        yield running.server_address[1]
        running.shutdown()
        thread.join()


def ask(port, method, path, body=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request(method, path, body, {name.replace("_", "-"): value for name, value in headers.items()})
    response = connection.getresponse()
    return response.status, response.read(), response.headers


def test_health_says_who_is_there(port):
    status, body, _ = ask(port, "GET", "/health")
    state = json.loads(body)
    assert (status, state["program"], state["working"]) == (200, "cpu-voice", 0)
    assert "zoey" in state["voices"]
    assert state["default_voice"] == "af_heart"


def test_transcribe_gives_the_same_shape_as_the_command_and_keeps_no_sound(port, worker):
    status, body, _ = ask(port, "POST", "/transcribe", b"hello")
    assert status == 200
    assert json.loads(body) == {
        "text": "hello", "seconds": 1.5, "words": [{"word": "hello", "start": 0.1, "end": 0.4}], "warnings": [],
    }  # fmt: skip
    assert not worker.files[0].exists()


def test_likely_phrases_are_passed_on_and_answered(port, worker, tmp_path, capsys):
    _, body, _ = ask(port, "POST", "/transcribe?expect=yes,no,not+now", b"now")
    assert worker.expect == ["yes", "no", "not now"]
    assert (json.loads(body)["text"], json.loads(body)["expected"]) == ("now", "no")
    assert json.loads(ask(port, "POST", "/transcribe?expect=yes", b"now")[1])["expected"] is None
    assert ask(port, "POST", "/transcribe?expect=%D1%81", b"now")[0] == 400

    note = tmp_path / "note.m4a"
    note.write_bytes(b"now")
    assert main(["transcribe", str(note), "--expect", "yes,no", "--port", str(port)]) == 0
    assert json.loads(capsys.readouterr().out)["expected"] == "no"
    assert main(["transcribe", str(note), "--expect", "42", "--port", str(port)]) == 1


def test_speak_gives_a_sound_file(port):
    status, body, headers = ask(port, "POST", "/speak", json.dumps({"text": "Hi you", "voice": "bf_emma"}))
    assert (status, headers["Content-Type"], headers["X-Seconds"]) == (200, "audio/wav", "0.025")
    assert headers["X-Voice"] == "bf_emma"
    with wave.open(io.BytesIO(body)) as sound:
        assert (sound.getnframes(), sound.getframerate()) == (600, 24_000)


def test_who_names_no_voice_gets_the_one_of_the_server(port):
    assert ask(port, "POST", "/speak", b'{"text": "a"}')[2]["X-Voice"] == "af_heart"


def test_times_are_worked_out_only_for_those_who_want_them(port):
    with_times = json.loads(ask(port, "POST", "/speak", b'{"text": "a b", "timings": true}')[1])
    without = json.loads(ask(port, "POST", "/speak", b'{"text": "a b", "timings": false}')[1])
    assert [word["word"] for word in with_times["words"]] == ["a", "b"]
    assert without["words"] == []
    assert without["wav"] == with_times["wav"]


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        ("/transcribe", b"not sound", 415), ("/transcribe", b"an hour", 413), ("/transcribe", b"explode", 500),
        ("/speak", b'{"text": " "}', 422), ("/speak", b"hello", 400), ("/speak", b"[]", 400), ("/speak", b'{"text": 5}', 400),
        ("/speak", b'{"text": "a", "voice": "../../etc/passwd"}', 400), ("/speak", b'{"text": "a", "voice": ["x"]}', 400),
        ("/speak", json.dumps({"text": "a" * 3001}).encode(), 413), ("/speak", b" " * 20_001, 413), ("/other", b"", 404),
    ],
)  # fmt: skip
def test_what_cannot_be_done_is_one_sentence_and_the_server_goes_on(port, path, body, status):
    got, answer, _ = ask(port, "POST", path, body)
    reason = json.loads(answer)["error"]
    assert got == status
    assert "secret" not in reason
    assert "cpu-voice-" not in reason  # the name of the temporary file
    assert ask(port, "GET", "/health")[0] == 200


def test_web_pages_and_foreign_names_are_refused(port):
    assert ask(port, "POST", "/transcribe", b"hello", Origin="https://example.com")[0] == 403
    assert ask(port, "POST", "/transcribe", b"hello", Host="evil.example")[0] == 403
    assert ask(port, "GET", "/health", Host=f"127.0.0.1.evil.example:{port}")[0] == 403


def test_a_body_without_a_length_is_refused(port):
    assert ask(port, "POST", "/transcribe", iter([b"hello"]))[0] == 411


def test_no_more_than_two_work_at_once_and_the_others_wait(port, worker):
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(ask(port, "POST", "/transcribe", b"slow")[0])) for _ in range(6)
    ]  # fmt: skip
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [200] * 6
    assert worker.most_together == 2


def test_who_waits_too_long_is_told(port, monkeypatch):
    monkeypatch.setattr(server, "QUEUE_SECONDS", 0.01)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(ask(port, "POST", "/transcribe", b"slow")[0])) for _ in range(3)
    ]  # fmt: skip
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == [200, 200, 503]


def test_work_that_takes_too_long_is_stopped(port, monkeypatch):
    monkeypatch.setattr(server, "WORK_SECONDS", -1)
    assert ask(port, "POST", "/speak", b'{"text": "a"}')[0] == 503
    assert ask(port, "GET", "/health")[0] == 200


def test_a_caller_who_leaves_half_way_frees_its_place(port):
    for _ in range(3):
        connection = http.client.HTTPConnection("127.0.0.1", port)
        connection.putrequest("POST", "/transcribe")
        connection.putheader("Content-Length", "1000")
        connection.endheaders(b"half")
        connection.close()
    assert ask(port, "POST", "/transcribe", b"hello")[0] == 200


def test_the_command_uses_a_running_server(port, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CPU_VOICE_MODELS", str(tmp_path / "none"))
    note = tmp_path / "note.m4a"
    note.write_bytes(b"cut off")
    assert main(["transcribe", str(note), "--port", str(port)]) == 0
    out, err = capsys.readouterr()
    assert set(json.loads(out)) == {"text", "seconds", "words"}
    assert "note.m4a is damaged or cut off" in err

    note.write_bytes(b"not sound")
    assert main(["transcribe", str(note), "--port", str(port)]) == 2
    assert capsys.readouterr().err == "note.m4a is not a sound file\n"

    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"Hello world")))
    out_file, times = tmp_path / "a.wav", tmp_path / "a.json"
    assert main(["speak", "--out", str(out_file), "--timings", str(times), "--port", str(port)]) == 0
    assert out_file.read_bytes()[:4] == b"RIFF"
    assert [word["word"] for word in json.loads(times.read_text())["words"]] == ["Hello", "world"]
    assert set(json.loads(times.read_text())) == {"seconds", "words"}


def test_the_command_does_what_is_too_long_for_the_server_by_itself(port, tmp_path):
    long = tmp_path / "long.m4a"
    long.write_bytes(b"an hour")
    assert remote.transcribe(port, long) is None
    assert remote.speak(port, "a" * 3001, "af_heart", timed=False) is None


def test_nobody_there_or_somebody_else(worker, tmp_path, monkeypatch):
    note = tmp_path / "note.m4a"
    note.write_bytes(b"hello")
    with server.VoiceServer(0, worker, "af_heart") as closed:
        port = closed.server_address[1]
    assert remote.transcribe(port, note) is None

    monkeypatch.setattr(server, "PROGRAM", "another program")
    with server.VoiceServer(0, worker, "af_heart") as other:
        threading.Thread(target=other.serve_forever, args=(0.01,)).start()
        assert remote.transcribe(other.server_address[1], note) is None
        other.shutdown()
    assert worker.files == []
