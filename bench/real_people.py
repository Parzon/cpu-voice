"""The same questions put to real people's voices: single words, and English from India and its neighbours.

    uv run --with pyarrow python bench/real_people.py [--every 3] [--expect yes,no,stop]

Downloads two files once (600 MB) into the model folder's neighbour "cpu-voice-bench":
- Speech Commands v0.02, test part (Google, CC BY 4.0): one second, one word, thousands of people
- Common Voice, speakers who said "India and South Asia" (Mozilla, CC0): read sentences, one per person
Counts right words for the first and word errors for the second.
"""

import argparse
import os
import re
import sys
import tempfile
import urllib.request
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as parquet

from cpu_voice.engines import Engines
from cpu_voice.models import model_folder
from cpu_voice.phrases import plain, to_phrases

HUB = "https://huggingface.co/datasets"
WORDS = (
    f"{HUB}/mteb/SpeechCommandsZeroshotv0.02/resolve/fe1b597b42c477cba88c86b47520436d959e7912"
    "/data/test-00000-of-00001.parquet"
)
SENTENCES = (
    f"{HUB}/ishands/commonvoice-indian_accent/resolve/e438aca479db7f4773411400fbd5ac11606fe2dd"
    "/data/train-00000-of-00009.parquet"
)
LABELS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
MOST_PER_WORD = {"yes": 150, "no": 150}
SPEAKERS = 400


def rows(address: str, name: str) -> Iterator[dict]:
    """The rows of a file that is downloaded when it is not there yet."""
    path = model_folder(os.environ).with_name("cpu-voice-bench") / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetching {name}", file=sys.stderr)
        urllib.request.urlretrieve(address, path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    for batch in parquet.ParquetFile(path).iter_batches(100):
        yield from batch.to_pylist()


def single_words() -> Iterator[tuple[bytes, str]]:
    """Recordings of one word, 60 of each and more of "yes" and "no"."""
    seen = Counter[str]()
    for row in rows(WORDS, "speech-commands.parquet"):
        if row["label"] < len(LABELS):
            word = LABELS[row["label"]]
            seen[word] += 1
            if seen[word] <= MOST_PER_WORD.get(word, 60):
                yield row["audio"]["bytes"], word


def sentences() -> Iterator[tuple[bytes, str]]:
    """One sentence each by many speakers, only those that two listeners approved."""
    speakers: set[str] = set()
    for row in rows(SENTENCES, "common-voice-india.parquet"):
        good = row["up_votes"] >= 2 and not row["down_votes"]
        if good and row["client_id"] not in speakers and len(speakers) < SPEAKERS:
            speakers.add(row["client_id"])
            yield row["audio"]["bytes"], row["sentence"]


def errors(said: list[str], heard: list[str]) -> int:
    """The fewest words to change, add or take away to get from one to the other."""
    line = list(range(len(heard) + 1))
    for row, word in enumerate(said, 1):
        above, line[0] = line[0], row
        for column, other in enumerate(heard, 1):
            above, line[column] = (
                line[column],
                min(line[column] + 1, line[column - 1] + 1, above + (word != other)),
            )
    return line[-1]


def main() -> None:
    """Measure and print."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--every", type=int, default=1, help="use only every so many recordings")
    parser.add_argument("--expect", default="", help="likely phrases, as for the program")
    arguments = parser.parse_args()
    expect = to_phrases(arguments.expect)
    engines = Engines(model_folder(os.environ), 8)
    asked, right, wrong = Counter[str](), Counter[str](), Counter[tuple[str, str]]()
    said_words = wrong_words = 0
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "recording"
        for place, (content, word) in enumerate(single_words()):
            if place % arguments.every:
                continue
            file.write_bytes(content)
            transcript = engines.transcribe(file, [], expect=expect)
            heard = transcript.expected or plain(transcript.text)
            asked[word] += 1
            right[word] += heard == word
            if heard != word:
                wrong[word, heard] += 1
        for place, (content, sentence) in enumerate(sentences()):
            if place % arguments.every:
                continue
            file.write_bytes(content)
            said = plain(re.sub("’", "'", sentence)).split()
            said_words += len(said)
            wrong_words += errors(said, plain(engines.transcribe(file, []).text).split())
    for word, count in asked.items():
        print(f"{word}: {right[word]} of {count} right")
    print(f"all single words: {100 * right.total() / asked.total():.1f}% right")
    for (word, heard), count in wrong.most_common(20):
        print(f"  {word!r} was heard as {heard!r} {count} times")
    print(f"sentences: {100 * wrong_words / said_words:.1f}% word errors in {said_words} words")


if __name__ == "__main__":
    sys.exit(main())
