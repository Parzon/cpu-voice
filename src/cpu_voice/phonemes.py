"""Words to phonemes: Kokoro's own dictionary (misaki), and a small model for words that are not in it."""

from typing import TYPE_CHECKING

from misaki.en import G2P

from cpu_voice.batches import Sounded
from cpu_voice.names import PHONEMES
from cpu_voice.sentences import Sentence
from cpu_voice.spelling import Speller

if TYPE_CHECKING:
    from misaki.token import MToken


class Pronouncer:
    """Turns sentences into phonemes for one accent."""

    def __init__(self, speller: Speller, *, british: bool) -> None:
        self._speller = speller
        self._g2p = G2P(british=british, fallback=self._guess, unk="")
        self._g2p.lexicon.golds.update(PHONEMES)

    def _guess(self, token: "MToken") -> tuple[str, int]:
        letters = "".join(letter for letter in token.text if letter.isalpha() or letter == "'")
        return (self._speller.phonemes(letters) if letters else ""), 1

    def pronounce(self, sentence: Sentence) -> list[Sounded]:
        """The phonemes of each written word of the sentence. A word that is not spoken has none.

        The sentence is looked at as a whole, because "read", "the" and "live" depend on their neighbours.
        """
        places = [word.index for word in sentence.words for _ in range(len(word.text) + 1) if word.text]
        sounds = {word.index: "" for word in sentence.words}
        _, tokens = self._g2p(sentence.text, preprocess=False)
        at = 0
        for token in tokens:
            if at < len(places) and token.phonemes:
                sounds[places[at]] += token.phonemes + (" " if token.whitespace else "")
            at += len(token.text) + len(token.whitespace)
        return [Sounded(index, " ".join(sound.split())) for index, sound in sounds.items()]
