"""Reading files, with the real ffmpeg. The sounds are made here."""

import os
import shutil
import subprocess

import pytest

np = pytest.importorskip("numpy")

from cpu_voice.decode import RATE, decode  # noqa: E402
from cpu_voice.errors import NotAudioError, VoiceError  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def make(path, *options, source="sine=frequency=440:duration=20"):
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, *options, str(path)], check=True)
    return path


def seconds(path, complaints=None):
    return sum(len(block) for block in decode(path, complaints if complaints is not None else [])) / RATE


@pytest.mark.parametrize("name", ["note.m4a", "note.mp3", "note.wav", "a name; with $(odd) 'signs'.flac"])
def test_every_usual_format_is_read(tmp_path, name):
    assert seconds(make(tmp_path / name)) == pytest.approx(20, abs=0.1)


def test_the_sound_of_a_video_that_starts_late_keeps_its_place(tmp_path):
    sound = make(tmp_path / "sound.wav", source="sine=duration=2")
    video = tmp_path / "video.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=duration=5:size=64x64", "-itsoffset", "3", "-i", str(sound), str(video)],
        check=True,
    )  # fmt: skip
    samples = np.concatenate(list(decode(video, [])))
    assert np.flatnonzero(abs(samples) > 0.05)[0] / RATE == pytest.approx(3, abs=0.05)


def test_a_file_that_was_cut_off_gives_what_is_left_and_a_complaint(tmp_path):
    whole = make(tmp_path / "whole.m4a", "-movflags", "+faststart")
    part = tmp_path / "part.m4a"
    part.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    complaints = []
    assert 2 < seconds(part, complaints) < 15
    assert complaints


@pytest.mark.parametrize("content", [b"", b"Dear diary, this is text.\n" * 100, os.urandom(50_000)])
def test_what_is_not_sound_is_refused(tmp_path, content):
    path = tmp_path / "note.m4a"
    path.write_bytes(content)
    with pytest.raises(NotAudioError, match=r"note\.m4a is not a sound file"):
        seconds(path)


def test_a_picture_is_refused(tmp_path):
    with pytest.raises(NotAudioError):
        seconds(make(tmp_path / "picture.png", "-frames:v", "1", source="color=size=64x64"))


def test_a_missing_file_is_another_error(tmp_path):
    with pytest.raises(VoiceError, match="there is no file") as caught:
        seconds(tmp_path / "nothing.m4a")
    assert not isinstance(caught.value, NotAudioError)


def test_ffmpeg_is_stopped_when_nobody_wants_the_rest(tmp_path):
    stream = decode(make(tmp_path / "long.wav", source="sine=duration=600"), [])
    next(stream)
    stream.close()
    assert not subprocess.run(["pgrep", "-f", str(tmp_path / "long.wav")], capture_output=True).stdout
