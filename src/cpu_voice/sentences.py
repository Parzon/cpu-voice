"""A text as sentences to speak, where every written word keeps its number.

The numbers are what makes exact word times possible: whatever a word turns into when it is read aloud, the sound
made for it still belongs to that one written word.
"""

import re
from dataclasses import dataclass

from cpu_voice.names import ABBREVIATIONS, MAY_END_A_SENTENCE, ONLY_WITH_DOT_AND_CAPITAL
from cpu_voice.reading import Around, read

OPENING = "\"'“‘([{*_`<|"
CLOSING = "\"'”’)]}*_`>|,.;:!?…"
MARKS = re.compile(r"\.{2,}|[,.;:!?…()“”]")
LIST_ITEM = re.compile(r"\s*(?:[-*•+]|\d{1,2}[.)]|#{1,6})\s+\S")
MARKDOWN_LINK = re.compile(r"\]\(\S*?\)")


@dataclass(frozen=True)
class SpokenWord:
    """What to say for the written word number `index`, with the punctuation that shapes the voice."""

    index: int
    opening: str
    said: str
    closing: str

    @property
    def text(self) -> str:
        return f"{self.opening}{self.said}{self.closing}" if self.said else self.closing.strip(",.;:!?…()“”")


@dataclass(frozen=True)
class Sentence:
    """Words said in one breath of meaning."""

    words: tuple[SpokenWord, ...]
    ends_paragraph: bool

    @property
    def text(self) -> str:
        return " ".join(word.text for word in self.words if word.text)


@dataclass(frozen=True)
class _Written:
    word: str
    starts_line: bool
    ends_line: bool
    """A line that ends on purpose: before an empty line or a list item, or after a heading or list item."""
    ends_paragraph: bool


def to_sentences(text: str) -> list[Sentence]:
    """Split a text into sentences. All their words together are `text.split()`, each once and in order."""
    written = _written_words(text)
    cores = [_strip(entry.word)[1] for entry in written]
    sentences: list[Sentence] = []
    words: list[SpokenWord] = []
    for index, entry in enumerate(written):
        before = cores[index - 1] if index else ""
        after = cores[index + 1] if index + 1 < len(cores) else ""
        opening, core, closing = _strip(entry.word)
        listed = entry.starts_line and re.fullmatch(r"\d{1,2}", core) is not None and closing in (".", ")")
        said, closing = _say(core, "," if listed else closing, Around(before, after))
        last = entry.ends_line or (
            not listed and _ends_sentence(core, closing, _next_word(written, index), after_number=before)
        )
        if not last and closing.startswith(".") and f"{core}.".lower() in ABBREVIATIONS:
            closing = closing[1:]
        marks = "—" if core in ("-", "–", "—", "--") and not entry.starts_line else _marks(closing)
        if last and said and not re.search(r"[.!?…]", marks) and not said.endswith("."):
            marks = marks.rstrip(",;:") + "."
        words.append(SpokenWord(index, _marks(opening), said, marks))
        if last or index == len(written) - 1:
            sentences.append(Sentence(tuple(words), entry.ends_paragraph))
            words = []
    return sentences


def _written_words(text: str) -> list[_Written]:
    lines = text.splitlines()
    written = []
    for number, line in enumerate(lines):
        following = lines[number + 1] if number + 1 < len(lines) else ""
        paragraph = not following.strip()
        stops = paragraph or bool(
            LIST_ITEM.match(line) and line.lstrip()[0] == "#" or LIST_ITEM.match(following)
        )
        words = line.split()
        written += [
            _Written(
                word, place == 0, stops and place == len(words) - 1, paragraph and place == len(words) - 1
            )
            for place, word in enumerate(words)
        ]
    return written


def _strip(word: str) -> tuple[str, str, str]:
    """Split a written word into the punctuation before, the word itself, and the punctuation after."""
    word = MARKDOWN_LINK.sub("", word)
    start = 0
    while start < len(word) and word[start] in OPENING and not re.match(r"<\d", word[start:]):
        start += 1
    end = len(word)
    while end > start and word[end - 1] in CLOSING:
        end -= 1
    return word[:start], word[start:end], word[end:]


def _say(core: str, closing: str, around: Around) -> tuple[str, str]:
    """The words to say and the punctuation left. The dot of an abbreviation is not the end of anything."""
    dotted = f"{core}." if closing.startswith(".") else core
    known = ABBREVIATIONS.get(dotted.lower())
    if (
        known
        and dotted.lower() in ONLY_WITH_DOT_AND_CAPITAL
        and not (dotted[0].isupper() and closing.startswith("."))
    ):
        known = None
    if core.lower() == "min" and not around.before[:1].isdigit():
        known = None
    if dotted.lower() == "no." and around.after[:1].isdigit():
        known = "number"
    if known:
        return known, closing[1:] if dotted != core and not _may_end(dotted) else closing
    said = read(core, around) if core else ""
    return said, closing[1:] if said.endswith(".") else closing


def _may_end(dotted: str) -> bool:
    return dotted.lower() in MAY_END_A_SENTENCE


def _next_word(written: list[_Written], index: int) -> str:
    return written[index + 1].word if index + 1 < len(written) else ""


def _ends_sentence(core: str, closing: str, following: str, after_number: str) -> bool:
    if not re.search(r"[.!?…]", closing):
        return False
    begins = _strip(following)[1][:1]
    if begins.islower():
        return False
    if "." in closing and not re.search(r"[!?]", closing):
        initial = len(core) == 1 and core.isupper() and not after_number[:1].isdigit() and core != "I"
        letters = re.fullmatch(r"([A-Za-z]\.)+[A-Za-z]", core) is not None
        return not initial and (not letters or _may_end(f"{core}."))
    return True


def _marks(punctuation: str) -> str:
    """Only the marks the voice reacts to, in the form it knows."""
    return "".join("…" if mark.startswith("..") else mark for mark in MARKS.findall(punctuation))
