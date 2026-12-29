"""The program as others call it."""

import io
import sys

import pytest

from cpu_voice import remote
from cpu_voice.__main__ import main


@pytest.fixture
def no_models(tmp_path, monkeypatch):
    monkeypatch.setenv("CPU_VOICE_MODELS", str(tmp_path / "no-models"))
    monkeypatch.setattr(remote, "is_there", lambda port: False)
    return tmp_path


def test_a_wrong_command_line_is_not_mistaken_for_a_file_without_sound(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["transcribe"])
    assert caught.value.code == 64
    assert "usage: cpu-voice" in capsys.readouterr().err


def test_a_missing_file_is_one_sentence_and_code_1(no_models, capsys):
    pytest.importorskip("onnx_asr")
    assert main(["transcribe", str(no_models / "nothing.m4a")]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.count("\n") == 1
    assert "there is no file" in err


def test_without_models_the_way_to_get_them_is_named(no_models, capsys):
    pytest.importorskip("onnx_asr")
    note = no_models / "note.m4a"
    note.write_bytes(b"x")
    assert main(["transcribe", str(note)]) == 1
    assert "cpu-voice fetch" in capsys.readouterr().err


def test_a_failed_speak_leaves_nothing_behind(no_models, capsys, monkeypatch):
    pytest.importorskip("onnx_asr")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"Hello")))
    assert main(["speak", "--out", str(no_models / "a.wav")]) == 1
    assert "cpu-voice fetch" in capsys.readouterr().err
    assert list(no_models.iterdir()) == []


@pytest.mark.parametrize(("text", "reason"), [(b"\xff\xfe", "not UTF-8"), (b"Hello", "there is no folder")])
def test_speak_says_what_is_wrong(no_models, capsys, monkeypatch, text, reason):
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(text)))
    assert main(["speak", "--out", str(no_models / "nowhere" / "a.wav")]) == 1
    assert reason in capsys.readouterr().err
