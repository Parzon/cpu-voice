"""Numbers as English words."""

ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["-", "-", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
WESTERN = ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"))
INDIAN = ((10**7, "crore"), (10**5, "lakh"), (1000, "thousand"))
ORDINALS = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
    "twelve": "twelfth",
}  # fmt: skip
LONGEST_AS_A_NUMBER = 15


def cardinal(number: int, *, indian: bool = False) -> str:
    """1234 is "one thousand two hundred and thirty-four"; with `indian`, 150000 is "one lakh fifty thousand"."""
    if number < 20:
        return ONES[number]
    if number < 100:
        return TENS[number // 10] + (f"-{ONES[number % 10]}" if number % 10 else "")
    if number < 1000:
        rest = f" and {cardinal(number % 100)}" if number % 100 else ""
        return f"{ONES[number // 100]} hundred{rest}"
    size, name = next((size, name) for size, name in (INDIAN if indian else WESTERN) if number >= size)
    words = f"{cardinal(number // size, indian=indian)} {name}"
    left = number % size
    if left:
        words += (" and " if left < 100 else " ") + cardinal(left, indian=indian)
    return words


def ordinal(number: int) -> str:
    """21 is "twenty-first"."""
    words = cardinal(number)
    cut = max(words.rfind(" "), words.rfind("-")) + 1
    last = words[cut:]
    if last in ORDINALS:
        last = ORDINALS[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return words[:cut] + last


def in_pairs(number: int) -> str:
    """A number of four digits the way years are read: "nineteen oh five", "twenty twenty-six", "two thousand"."""
    high, low = divmod(number, 100)
    if number % 1000 < 10:
        return cardinal(number)
    if low == 0:
        return f"{cardinal(high)} hundred"
    return f"{cardinal(high)} {'oh ' if low < 10 else ''}{cardinal(low)}"


def digits(text: str) -> str:
    """Each digit by itself."""
    return " ".join(ONES[int(digit)] for digit in text)


def spoken(text: str) -> str:
    """Read a plain number as written: "1,234", "3.50", "2026", "1.2.3", "007", "1,50,000"."""
    whole, *fractions = text.split(".")
    parts = [_whole(whole)] if whole else []
    if len(fractions) == 1:
        parts.append(digits(fractions[0]))
    else:
        parts += [_whole(part) for part in fractions]
    return " point ".join(parts) if whole else "point " + " point ".join(parts)


def _whole(text: str) -> str:
    groups = text.split(",")
    plain = "".join(groups)
    if len(plain) > LONGEST_AS_A_NUMBER or (len(plain) > 1 and plain[0] == "0"):
        return digits(plain)
    number = int(plain)
    if len(groups) == 1 and len(plain) == 4 and number < 2100:
        return in_pairs(number)
    indian = len(groups) > 2 and all(len(group) == 2 for group in groups[1:-1])
    return cardinal(number, indian=indian)
