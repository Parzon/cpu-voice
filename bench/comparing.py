"""Compare what was said with what was heard, word by word."""

import re

from cpu_voice.sentences import to_sentences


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


def as_spoken(text: str) -> list[str]:
    """The words as they are read aloud, so that "$5" and "five dollars" are the same."""
    said = " ".join(sentence.text for sentence in to_sentences(text)).lower()
    said = (
        said.replace("ayemm", "am").replace("peeyemm", "pm").replace("mister", "mr").replace("doctor", "dr")
    )
    said = re.sub(
        r"\b(and|slash|dot)\b", " ", said
    )  # "one hundred and five", and what a transcript writes as a sign
    words = re.sub(r"[^a-z']+", " ", said).split()
    return [" ".join(words).replace(" ", "")] if len(words) < 3 else words
