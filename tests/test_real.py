"""With the real models and ffmpeg. Runs only when asked: CPU_VOICE_REAL=1 uv run pytest tests/test_real.py"""

import json
import os
import re
import subprocess
import sys

import pytest

from cpu_voice.models import model_folder

pytestmark = pytest.mark.skipif(
    not os.environ.get("CPU_VOICE_REAL"), reason="set CPU_VOICE_REAL=1 to use the models"
)

TEXT = """Good morning, Dr. Rao. The meeting with Priya moved to 10:30 a.m. on 5 January.

Bring 24 copies of the report — it costs $3.50 to print one. Then read the notes on Qwen3.5-4B again."""
HEARD = "good morning doctor rao the meeting with priya moved to"
EXPECTED = (
    "yes,no,stop,more,next,quiet,cancel,not now,go on,repeat that,louder,softer,later,never mind,the first one,"
    "the second one,the third one,the last one,okay,sure,thank you,help,pause,play,go back,tell me more,be quiet"
).split(",")
"""27 phrases, as many as the voice orchestrator sends."""
MOST_BYTES = 100_000_000
NO_SERVER = ["--port", "1"]


def run(*arguments, given=b""):
    return subprocess.run(
        [sys.executable, "-m", "cpu_voice", *arguments, *NO_SERVER], input=given, capture_output=True
    )


def plain(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower().replace("dr.", "doctor"))


@pytest.mark.parametrize("voice", ["zoey", "af_heart", "bm_george"])
def test_what_is_said_is_what_is_heard(tmp_path, voice):
    wav, note, times = tmp_path / "a.wav", tmp_path / "a.m4a", tmp_path / "a.json"
    done = run("speak", "--out", str(wav), "--timings", str(times), "--voice", voice, given=TEXT.encode())
    assert (done.returncode, done.stderr) == (0, b"")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), str(note)], check=True)
    done = run("transcribe", str(note))
    assert (done.returncode, done.stderr) == (0, b"")
    heard, said = json.loads(done.stdout), json.loads(times.read_text())
    assert plain(heard["text"]).startswith(HEARD)
    assert [word["word"] for word in said["words"]] == TEXT.split()
    assert heard["seconds"] == pytest.approx(said["seconds"], abs=0.2)
    ours = next(word["start"] for word in said["words"] if word["word"] == "meeting")
    theirs = next(word["start"] for word in heard["words"] if word["word"] == "meeting")
    assert ours == pytest.approx(theirs, abs=0.25)


def test_without_phonon_the_fallback_speaks(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    for part in model_folder(os.environ).iterdir():
        if not part.name.startswith("phonon"):
            (models / part.name).symlink_to(part)
    out = tmp_path / "a.wav"
    done = subprocess.run(
        [sys.executable, "-m", "cpu_voice", "speak", "--out", str(out), *NO_SERVER],
        input=b"Hello there.", capture_output=True, env={**os.environ, "CPU_VOICE_MODELS": str(models)},
    )  # fmt: skip
    assert done.returncode == 0
    assert b"the voice zoey cannot be loaded, af_heart spoke instead" in done.stderr
    assert out.stat().st_size > 20_000


def test_a_word_in_a_long_silence_takes_little_memory(tmp_path):
    """The server was killed for this: every request kept the chances of all 8,000 pieces for every phrase."""
    import tracemalloc

    import numpy as np

    from cpu_voice.ears import ListeningModels

    noise = np.random.default_rng(1).normal(0, 0.05, 28 * 16_000).astype(np.float32)
    ears = ListeningModels(model_folder(os.environ), 8).for_one_recording()
    tracemalloc.start()
    ears.which(noise, EXPECTED)
    _, highest = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert highest < MOST_BYTES


def test_noise_and_silence_have_no_words(tmp_path):
    for name, source in (
        ("silence", "anullsrc=duration=40"),
        ("noise", "anoisesrc=duration=40:amplitude=0.05"),
    ):
        path = tmp_path / f"{name}.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, str(path)], check=True)
        assert json.loads(run("transcribe", str(path)).stdout)["words"] == []
