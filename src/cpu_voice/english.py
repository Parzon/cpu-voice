"""Which pieces of words may be written: those of English.

Parakeet v3 knows 25 languages and guesses the language from the sound. A single short word is too little to guess
from, and "stop" became "Стоп". So while it decides on the next piece, pieces with letters that English does not have
are not offered, nor are the signs it makes for itself, such as "<|de|>".
"""


def may_be_written(piece: str) -> bool:
    """Whether an English transcript may contain this piece of the model's vocabulary."""
    if piece.startswith("<") and piece.endswith(">"):
        return False
    return not any((letter.isalpha() and not letter.isascii()) or letter in "¿¡" for letter in piece)
