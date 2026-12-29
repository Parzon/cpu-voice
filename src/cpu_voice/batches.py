"""How much text the voice gets at a time.

Kokoro sounds best with 100 to 200 phonemes: with a few it is unsteady, with more than 400 it hurries, and 510 is
all it takes. So short sentences are put together until there is enough, and only a giant sentence is cut.
"""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

TOO_FEW = 40
ENOUGH = 100
MOST_TOGETHER = 250
MOST = 400
LONGEST = 500
CLAUSE_MARKS = ",;:—)"
PAUSE_MARKS = ' ,.;:!?—…()“”"'


@dataclass(frozen=True)
class Sounded:
    """The written word number `index` and its phonemes, with the punctuation it carries."""

    index: int
    phonemes: str


@dataclass
class Batch:
    """What the voice says in one go, and the pause that belongs after it."""

    words: list[Sounded] = field(default_factory=list)
    ends_paragraph: bool = False
    ends_sentence: bool = True

    @property
    def phonemes(self) -> str:
        return " ".join(word.phonemes for word in self.words if word.phonemes)

    @property
    def has_sound(self) -> bool:
        return any(word.phonemes.strip(PAUSE_MARKS) for word in self.words)

    def spans(self) -> Iterator[tuple[int, int, int]]:
        """For each word its number, and where its sound begins and ends in `phonemes`, punctuation left out.

        A word without a sound of its own begins and ends at the same place.
        """
        at = 0
        for word in self.words:
            start = at + len(word.phonemes) - len(word.phonemes.lstrip(PAUSE_MARKS))
            end = at + len(word.phonemes.rstrip(PAUSE_MARKS))
            if end <= start:
                before = max(at - 1, 0)
                yield word.index, before, before
            else:
                yield word.index, start, end
            at += len(word.phonemes) + 1 if word.phonemes else 0


def to_batches(sentences: Iterable[tuple[Sequence[Sounded], bool]]) -> Iterator[Batch]:
    """Group sentences, each with whether it ends a paragraph, into batches of a good length."""
    batch = Batch()
    for words, ends_paragraph in sentences:
        for part in _cut(list(words)):
            size, more = len(batch.phonemes), sum(len(word.phonemes) + 1 for word in part.words)
            full = (
                (size >= TOO_FEW and batch.ends_paragraph)
                or (size >= ENOUGH and more >= TOO_FEW)
                or (size >= TOO_FEW and size + more > MOST_TOGETHER)
                or size + more > LONGEST
            )
            if batch.words and (full or not batch.ends_sentence):
                yield batch
                batch = Batch()
            batch.words += part.words
            batch.ends_sentence = part.ends_sentence
            batch.ends_paragraph = ends_paragraph and part.ends_sentence
    if batch.words:
        yield batch


def _cut(words: list[Sounded]) -> Iterator[Batch]:
    """Cut a sentence that is too long, near its middle: at a comma or the like if there is one, else between words."""
    if sum(len(word.phonemes) + 1 for word in words) <= MOST or len(words) < 2:
        yield Batch(words)
        return
    ends, total = [], 0
    for word in words:
        total += len(word.phonemes) + 1
        ends.append(total)
    inner = range(len(words) - 1)
    clauses = [place for place in inner if words[place].phonemes[-1:] in tuple(CLAUSE_MARKS)]
    clauses = [place for place in clauses if total / 5 < ends[place] < total * 4 / 5]
    cut = min(clauses or inner, key=lambda place: abs(ends[place] - total / 2)) + 1
    yield from (Batch(part.words, ends_sentence=False) for part in _cut(words[:cut]))
    yield from _cut(words[cut:])
