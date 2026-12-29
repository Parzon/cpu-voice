"""How often a command of one to three words is heard right.

    uv run python bench/short_commands.py [--only yes,no,stop] [--expect yes,no,stop]

Speaks every line of commands.txt with all voices, puts silence and pink noise around it, sends it through AAC as a
phone does, transcribes it with the installed models and counts. The noise is the same in every run. Takes about
five minutes; nothing is kept.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from cpu_voice.engines import Engines
from cpu_voice.models import VOICES, model_folder
from cpu_voice.phrases import plain, to_phrases
from cpu_voice.speak import RATE

NOISES = {"quiet": 0.0, "room": 0.012, "kitchen": 0.04}
"""Loudness of the noise behind the voice; a voice is about 0.1."""
SILENCES = (0.05, 0.3, 1.5)
"""Seconds before and after the words."""
SAME = {
    "ok": "okay",
    "2": "two",
    "10 minutes": "ten minutes",
    "1st": "first",
    "2nd": "second",
    "3rd": "third",
}


def pink_noise(length: int, seed: int) -> np.ndarray:
    """Noise like a fan or a street: every octave equally loud."""
    spectrum = np.fft.rfft(np.random.default_rng(seed).standard_normal(length))
    noise = np.fft.irfft(spectrum / np.sqrt(np.maximum(np.arange(len(spectrum)), 1)), length)
    return noise / np.sqrt(np.mean(noise**2))


def same(heard: str, command: str) -> bool:
    """Whether the words are the same, whatever the capitals, marks and digits."""
    words = plain(heard)
    for written, said in SAME.items():
        words = re.sub(rf"\b{written}\b", said, words)
    return words == plain(command)


def write_note(path: Path, sound: np.ndarray) -> None:
    """Write the sound as the phone would send it."""
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "f32le",
        "-ar",
        str(RATE),
        "-ac",
        "1",
        "-i",
        "-",
        "-b:a",
        "48k",
    ]
    subprocess.run([*command, str(path)], input=sound.astype("<f4").tobytes(), check=True)


def main() -> None:
    """Measure and print."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", help="these commands, separated by commas, instead of all")
    parser.add_argument("--expect", default="", help="likely phrases, as for the program")
    arguments = parser.parse_args()
    expect = to_phrases(arguments.expect)
    commands = Path(__file__).with_name("commands.txt").read_text("utf-8").splitlines()
    if arguments.only:
        commands = arguments.only.split(",")
    engines = Engines(model_folder(os.environ), 8)
    right, asked, wrong = Counter[str](), Counter[str](), Counter[tuple[str, str]]()
    with tempfile.TemporaryDirectory() as folder:
        note = Path(folder) / "note.m4a"
        for command in commands:
            for voice in VOICES:
                pieces: list[np.ndarray] = []
                engines.speak(f"{command.capitalize()}.", voice, pieces.append)
                for noise, level in NOISES.items():
                    for silence in SILENCES:
                        sound = np.pad(np.concatenate(pieces), int(silence * RATE))
                        write_note(note, sound + level * pink_noise(len(sound), seed=len(sound)))
                        transcript = engines.transcribe(note, [], expect=expect)
                        heard = transcript.expected or transcript.text
                        good = same(heard, command)
                        for group in (
                            "all",
                            noise,
                            f"{silence} s around",
                            *([command] if command in ("yes", "no") else []),
                        ):
                            asked[group] += 1
                            right[group] += good
                        if not good:
                            wrong[command, heard] += 1
    for group, count in asked.items():
        print(f"{group}: {right[group]} of {count} right, {100 * right[group] / count:.1f}%")
    for (command, heard), count in wrong.most_common(40):
        print(f"  {command!r} was heard as {heard!r} {count} times")


if __name__ == "__main__":
    sys.exit(main())
