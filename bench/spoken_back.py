"""Say sentences, listen to them again, and show every difference.

    uv run python bench/spoken_back.py [--voice zoey] [--rounds 3] [FILE]

FILE has one text per line; without it, agent_sentences.txt: things a voice assistant says. Spelling differs without
being wrong ("Kwen"), so read the list and judge by ear or sense. A voice that skips or invents words shows here.
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

from comparing import as_spoken, errors

from cpu_voice.engines import Engines
from cpu_voice.models import VOICES, model_folder
from cpu_voice.sound import WavFile
from cpu_voice.speak import RATE


def main() -> None:
    """Measure and print."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", type=Path, nargs="?", default=Path(__file__).with_name("agent_sentences.txt"))
    parser.add_argument("--voice", choices=VOICES, default=VOICES[0])
    parser.add_argument(
        "--rounds", type=int, default=1, help="Phonon says the same text a little differently each time"
    )
    arguments = parser.parse_args()
    texts = [line for line in arguments.file.read_text("utf-8").splitlines() if line.strip()]
    engines = Engines(model_folder(os.environ), 8)
    engines.warm_up(arguments.voice)
    words = wrong = 0
    sound_seconds = work_seconds = 0.0
    differences: dict[tuple[str, str], int] = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "said.wav"
        for _ in range(arguments.rounds):
            for text in texts:
                begin = time.perf_counter()
                with WavFile(path, RATE) as file:
                    spoken = engines.speak(text, arguments.voice, file.write)
                work_seconds += time.perf_counter() - begin
                sound_seconds += spoken.seconds
                heard = engines.transcribe(path, []).text
                said = as_spoken(text)
                missed = errors(said, as_spoken(heard))
                words, wrong = words + len(said), wrong + missed
                if missed:
                    differences[text, heard] = differences.get((text, heard), 0) + 1
    for (text, heard), count in differences.items():
        print(f"{count}x  {text}\n    {heard}")
    print(f"{arguments.voice}: {wrong} of {words} words differ, {100 * wrong / words:.1f}%")
    print(f"{work_seconds / sound_seconds:.2f} s of work for a second of sound, {sound_seconds:.0f} s in all")


if __name__ == "__main__":
    sys.exit(main())
