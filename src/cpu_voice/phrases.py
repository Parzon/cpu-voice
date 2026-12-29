"""Phrases a caller expects, in plain words, and how the model would write them."""

import re

MOST_PHRASES = 40
LONGEST_PHRASE = 40
LONGEST_PIECE = 16

type Pieces = tuple[int, ...]


def plain(text: str) -> str:
    """The words alone: "No, leave it!" becomes "no leave it"."""
    return " ".join(re.sub(r"[^\w']+", " ", text.lower()).split())


def is_phrase(text: str) -> bool:
    """Whether a phrase can be expected: a few words of English letters."""
    return len(text) <= LONGEST_PHRASE and re.fullmatch(r"[a-z']+( [a-z']+)*", text) is not None


def to_phrases(wish: str) -> list[str]:
    """Phrases separated by commas, in plain words, each once. Raises ValueError for anything else."""
    phrases = list(dict.fromkeys(phrase for part in wish.split(",") if (phrase := plain(part))))
    if len(phrases) > MOST_PHRASES or not all(map(is_phrase, phrases)):
        raise ValueError(f"expect takes up to {MOST_PHRASES} phrases of English words, separated by commas")
    return phrases


def ways_to_write(phrase: str, numbers: dict[str, int]) -> list[Pieces]:
    """The phrase as the model would write it: "Not now" with and without a full stop, in the fewest pieces."""
    sentence = f" {phrase[0].upper()}{phrase[1:]}"
    return [pieces for text in (sentence, f"{sentence}.") if (pieces := _in_pieces(text, numbers))]


def _in_pieces(text: str, numbers: dict[str, int]) -> Pieces:
    fewest: dict[int, Pieces] = {0: ()}
    for begin in range(len(text)):
        if begin not in fewest:
            continue
        for end in range(begin + 1, min(len(text), begin + LONGEST_PIECE) + 1):
            number = numbers.get(text[begin:end])
            if number is None or (end in fewest and len(fewest[end]) <= len(fewest[begin]) + 1):
                continue
            fewest[end] = (*fewest[begin], number)
    return fewest.get(len(text), ())
