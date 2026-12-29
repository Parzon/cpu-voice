"""What a written word sounds like when read aloud: numbers, dates, money, units, addresses, model names.

Every function takes one written word without the punctuation around it, and gives the words to say, or None when
the rule does not apply. The words around it matter for some: "29" before "December" is a day.
"""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from cpu_voice.names import (
    CURRENCIES,
    MONTHS,
    RESPELLED,
    SCALE_WORDS,
    SCALES,
    SIGNS,
    SPECIAL,
    SPELLED_OUT,
    UNITS,
    UNITS_ONLY_ATTACHED,
)
from cpu_voice.numerals import ONES, TENS, cardinal, digits, in_pairs, ordinal, spoken

NUMBER = r"[0-9]{1,3}(?:,[0-9]{2,3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)*|\.[0-9]+"
MONEY = re.compile(rf"(?:US|A|C|HK|S)?([$£€₹¥])({NUMBER})(?:(k|m|mn|b|bn|t|tn|cr|L)|\+)?", re.IGNORECASE)
MONEY_RANGE = re.compile(rf"([$£€₹¥])({NUMBER})[-–]\1?({NUMBER})(k|m|mn|b|bn|t|tn|cr)?", re.IGNORECASE)
MEASURE = re.compile(rf"({NUMBER})([a-z°/]+)", re.IGNORECASE)
RANGE = re.compile(rf"({NUMBER})([a-z%°]*)[-–—]({NUMBER})([a-z%°]*)", re.IGNORECASE)
CLOCK = re.compile(r"([0-9]{1,2})(?::([0-9][0-9]))?(?::[0-9][0-9])?(am|pm|a\.m|p\.m)?", re.IGNORECASE)
ADDRESS = re.compile(
    r"(?:https?://|www\.)\S+|(?:[\w-]+\.)+(?:com|org|net|io|ai|dev|co|in|uk|edu|gov|eu)(?:/\S*)?"
)
NEVER_UNITS = {"B", "S", "H", "G"}
"""5G is no weight, and 30B counts billions."""
NO_ACCENT = {
    "ß": "ss",
    "æ": "ae",
    "Æ": "Ae",
    "œ": "oe",
    "ø": "o",
    "Ø": "O",
    "ł": "l",
    "Ł": "L",
    "đ": "d",
    "ı": "i",
}
LONGEST_PATH = 40
SHORT_MONTHS = {month[:3].lower() for month in MONTHS} | {"sept"}


@dataclass(frozen=True)
class Around:
    """The written words next to this one, without their punctuation."""

    before: str = ""
    after: str = ""


def read(word: str, around: Around) -> str:
    """The words to say for one written word. Empty when there is nothing to say, as for a lone dash."""
    word = _plain_letters(word).replace("’", "'").replace("−", "-")
    if word.lower() in SPECIAL:
        return SPECIAL[word.lower()]
    for rule in RULES:
        said = rule(word, around)
        if said is not None:
            return said
    return _letters_only(word)


def _sign_alone(word: str, around: Around) -> str | None:
    if word in ("-", "/") and not (_is_number(around.before) and _is_number(around.after)):
        return ""
    if word in SIGNS:
        return SIGNS[word]
    return None if any(letter.isalnum() for letter in word) else ""


def _sign_in_front(word: str, around: Around) -> str | None:
    if (
        len(word) > 1
        and word[0] in "+-~≈<>≤≥±×="
        and (word[1].isdigit() or word[1] in CURRENCIES or word[1] == ".")
    ):
        return f"{SIGNS[word[0]]} {read(word[1:], Around(after=around.after))}"
    return None


def _money(word: str, around: Around) -> str | None:
    match = MONEY.fullmatch(word)
    if not match:
        return None
    sign, number, scale = match.groups()
    one, many, small_one, small_many = CURRENCIES[sign]
    if scale:
        return f"{_amount(number)} {SCALES[scale.lower()]} {many}"
    if around.after.lower() in SCALE_WORDS:
        return _amount(number)
    whole, _, rest = number.partition(".")
    if not (len(rest) == 2 and rest.isdigit() and small_one and whole):
        return f"{_amount(number)} {one if number == '1' else many}"
    small = f"{cardinal(int(rest))} {small_one if int(rest) == 1 else small_many}"
    large = f"{_amount(whole)} {one if whole == '1' else many}"
    if not whole.strip("0"):
        return small
    return f"{large} and {small}" if int(rest) else large


def _money_range(word: str, around: Around) -> str | None:
    if not (match := MONEY_RANGE.fullmatch(word)):
        return None
    sign, low, high, scale = match.groups()
    end = f" {SCALES[scale.lower()]}" if scale else ""
    return f"{_amount(low)} to {_amount(high)}{end} {CURRENCIES[sign][1]}"


def _millions_of_money(word: str, around: Around) -> str | None:
    """The "billion" of "$3.5 billion" also says the dollars."""
    before = MONEY.fullmatch(around.before)
    if before and not before[3] and word.lower() in SCALE_WORDS:
        return f"{word} {CURRENCIES[before[1]][1]}"
    return None


def _per(word: str, around: Around) -> str | None:
    left, slash, right = word.partition("/")
    if slash and right.isalpha() and re.fullmatch(rf"[$£€₹¥]?({NUMBER})\w{{0,3}}", left):
        return f"{read(left, Around())} per {read(right, Around())}"
    return None


def _date(word: str, around: Around) -> str | None:
    if match := re.fullmatch(r"((?:19|20)[0-9][0-9])-([0-9][0-9])-([0-9][0-9])", word):
        year, month, day = map(int, match.groups())
    elif match := re.fullmatch(r"([0-9]{1,2})[/.]([0-9]{1,2})[/.]((?:19|20)[0-9][0-9])", word):
        day, month, year = map(int, match.groups())
        if month > 12:
            day, month = month, day
    elif re.fullmatch(r"[0-9]{1,2}", word) and 1 <= int(word) <= 31:
        if _is_month(around.after):
            the = "" if around.before.lower() == "the" else "the "
            return f"{the}{ordinal(int(word))} of"
        return ordinal(int(word)) if _is_month(around.before) else None
    else:
        return None
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"{MONTHS[month - 1]} {ordinal(day)}, {in_pairs(year)}"


def _is_month(word: str) -> bool:
    return word in MONTHS or (word[:1].isupper() and word.lower() in SHORT_MONTHS)


def _clock(word: str, around: Around) -> str | None:
    match = CLOCK.fullmatch(word)
    if not match or not (match[2] or match[3]) or int(match[1]) > 24 or int(match[2] or 0) > 59:
        return None
    hour, minute = int(match[1]), match[2]
    half = match[3] or around.after
    half = {"a": "ayemm", "p": "peeyemm"}[half[0].lower()] if re.fullmatch(r"(?i)[ap]\.?m\.?", half) else ""
    said = cardinal(hour)
    if minute == "00":
        said += "" if half else (" hundred" if hour > 12 or match[1][0] == "0" else " o'clock")
    elif minute:
        said += f" oh {cardinal(int(minute))}" if minute[0] == "0" else f" {cardinal(int(minute))}"
    return f"{said} {half}" if match[3] else said


def _half_of_day(word: str, around: Around) -> str | None:
    if re.fullmatch(r"(?i)[ap]\.?m", word) and around.before[:1].isdigit():
        return "ayemm" if word[0] in "aA" else "peeyemm"
    return None


def _counted(word: str, around: Around) -> str | None:
    if word.endswith("%") and _is_number(word[:-1]):
        return f"{_amount(word[:-1])} percent"
    if match := re.fullmatch(rf"({NUMBER})[x×]", word):
        return f"{_amount(match[1])} times"
    if match := re.fullmatch(r"([0-9]{1,12})(st|nd|rd|th)", word):
        return ordinal(int(match[1]))
    if match := re.fullmatch(r"((?:1[89]|20)?[0-9]0)'?s", word):
        return _plural(spoken(match[1]))
    if match := re.fullmatch(rf"({NUMBER})([kKMBT])\+?", word):
        return f"{_amount(match[1])} {'K' if match[2] == 'K' else SCALES[match[2].lower()]}"
    return None


def _measure(word: str, around: Around) -> str | None:
    if (match := MEASURE.fullmatch(word)) and match[2].lower() in UNITS and match[2] not in NEVER_UNITS:
        return f"{_amount(match[1])} {_unit(match[2], match[1])}"
    lower = word.lower()
    if lower in UNITS and lower not in UNITS_ONLY_ATTACHED and ("/" in word or _is_number(around.before)):
        return _unit(word, around.before)
    return None


def _plural(words: str) -> str:
    return words[:-1] + "ies" if words.endswith("y") else words + "s"


def _unit(unit: str, number: str) -> str:
    return UNITS[unit.lower()][0 if number == "1" else 1]


def _range(word: str, around: Around) -> str | None:
    match = RANGE.fullmatch(word)
    if match and match[2] in ("", match[4]) and not _is_phone(word):
        low, _, high, unit = match.groups()
        return f"{read(low, Around())} to {read(high + unit, Around(after=around.after))}"
    return None


def _number(word: str, around: Around) -> str | None:
    if not _is_number(word):
        return (
            re.sub(r"[0-9]+", lambda found: f" {digits(found[0])} ", word).strip()
            if _is_phone(word)
            else None
        )
    if re.fullmatch(r"[2-9][0-9]{3}", word) and around.before.isupper() and around.before.isalpha():
        return in_pairs(int(word))  # RTX 4090
    if around.before.lower() == "no":
        return cardinal(int(word)) if word.isdigit() else spoken(word)
    return spoken(word)


def _is_phone(word: str) -> bool:
    return bool(re.fullmatch(r"[0-9]{3,5}-[0-9]{3,5}(-[0-9]{3,5})+|[0-9]{5}-[0-9]{5}", word))


def _version(word: str, around: Around) -> str | None:
    if match := re.fullmatch(r"[vV]([0-9]+(?:\.[0-9]+)*)", word):
        return f"version {spoken(match[1])}"
    if match := re.fullmatch(r"#([0-9]+)", word):
        return f"number {spoken(match[1])}"
    return None


def _address(word: str, around: Around) -> str | None:
    if re.fullmatch(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", word):
        name, _, host = word.partition("@")
        return f"{_dotted(name)} at {_dotted(host)}"
    if re.fullmatch(r"@\w+", word):
        return f"at {_name(word[1:])}"
    if not ADDRESS.fullmatch(word):
        return None
    host, _, path = re.sub(r"^(https?://)?(www\.)?", "", word).partition("/")
    path = path.rstrip("/")
    said = _dotted(host.partition(":")[0])
    if path and len(path) <= LONGEST_PATH and re.fullmatch(r"[\w./-]+", path):
        said += "".join(f" slash {_dotted(part)}" for part in path.split("/") if part)
    return said


def _path(word: str, around: Around) -> str | None:
    if re.fullmatch(r"~?/?[\w.-]+(/[\w.-]+)+/?", word) and (
        word[0] in "~/" or "." in word or word.count("/") > 1
    ):
        parts = [_dotted(part) for part in word.strip("~/").split("/") if part]
        return ("slash " if word[0] in "~/" else "") + " slash ".join(parts)
    if "/" in word:
        return " ".join(filter(None, (read(part, Around()) for part in word.split("/"))))
    if re.fullmatch(r"\.?[A-Za-z][\w-]*(\.[A-Za-z][\w-]*)+", word) and not re.fullmatch(
        r"([A-Za-z]\.)+[A-Za-z]", word
    ):
        return _dotted(word)
    return None


def _dotted(text: str) -> str:
    return " dot ".join(_name(part) for part in text.split(".") if part)


def _made_of_parts(word: str, around: Around) -> str | None:
    """Model names and the like: "Qwen3.5-4B", "GPT-5.2", "x86_64", "cpu-voice", "FlightDeck"."""
    if re.fullmatch(r"([A-Za-z]\.)+[A-Za-z]", word):
        return f"{word}."  # U.S. is said letter by letter
    if match := re.fullmatch(r"([0-9]+)[x×]([0-9]+)", word):
        return f"{_name(match[1])} by {_name(match[2])}"
    if re.fullmatch(r"[A-Za-z]+", word) and word.lower() not in RESPELLED and word.lower() not in SPELLED_OUT:
        return (
            _name(word) if re.search(r"[a-z]{2}[A-Z][a-z]", word) and word not in KNOWN_AS_WRITTEN else None
        )
    if word.lower() in RESPELLED or word.lower() in SPELLED_OUT:
        return _name(word)
    plain = re.fullmatch(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", word)
    if plain and not any(
        part.lower() in RESPELLED or part.lower() in SPELLED_OUT for part in word.split("-")
    ):
        return None
    return _name(word) if re.fullmatch(r"[\w.+'-]+", word) and word.isascii() else None


KNOWN_AS_WRITTEN = {"GitHub", "YouTube", "JavaScript", "PlayStation", "LaTeX"}


def _name(text: str) -> str:
    """Take a name apart at hyphens, underscores, capitals and digits, and say the parts one by one."""
    said: list[str] = []
    for part in re.split(r"[-_+]", text):
        if (whole := _known(part)) is not None:
            said.append(whole)
            continue
        for piece in re.findall(r"[0-9]+(?:\.[0-9]+)*|[A-Z]+(?![a-z])|[A-Z]?[a-z']+|[^\W0-9_]+", part):
            if piece[0].isdigit():
                pairs = re.fullmatch(r"[1-9][0-9]{3}", piece)
                if said and re.split("[ -]", said[-1])[-1] in SMALL_NUMBERS and part != text:
                    said[-1] += ","  # "3.1-8B" is not three point eighteen
                said.append(in_pairs(int(piece)) if pairs else spoken(piece))
            else:
                known = _known(piece)
                said.append(piece if known is None else known)
    return " ".join(said)


SMALL_NUMBERS = {*ONES, *TENS}


def _known(text: str) -> str | None:
    lower = text.lower()
    if lower in RESPELLED:
        return RESPELLED[lower]
    if lower in SPELLED_OUT:
        return text[:-1].upper() + "s" if lower.endswith("s") and lower[:-1] in SPELLED_OUT else text.upper()
    return None


def _letters_only(word: str) -> str:
    """The word as it is, without what an English voice cannot say: pictures, and letters of other scripts."""
    kept = "".join(letter for letter in word if letter.isascii() and (letter.isalpha() or letter in "'-"))
    return kept.strip("-") if any(letter.isalpha() for letter in kept) else ""


def _plain_letters(word: str) -> str:
    """ "café" becomes "cafe": the dictionaries know no accents. Signs such as "½" and "°" stay."""
    letters = []
    for letter in unicodedata.normalize("NFC", word):
        if letter.isalpha() and not letter.isascii():
            letters.append(NO_ACCENT.get(letter) or unicodedata.normalize("NFKD", letter)[0])
        else:
            letters.append(letter)
    return "".join(letters)


def _is_number(word: str) -> bool:
    return bool(re.fullmatch(NUMBER, word))


def _amount(number: str) -> str:
    """A number that counts something, so never read as a year."""
    return cardinal(int(number)) if number.isdigit() and len(number) < 13 else spoken(number)


RULES: tuple[Callable[[str, Around], str | None], ...] = (
    _sign_alone, _sign_in_front, _money, _money_range, _millions_of_money, _date, _clock, _half_of_day, _counted, _measure, _per, _range, _number, _version,
    _address, _path, _made_of_parts,
)  # fmt: skip
