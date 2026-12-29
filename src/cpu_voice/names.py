"""Words that must not be read the way they are spelled. Add one here when you hear it said wrong."""

ABBREVIATIONS = {
    "mr.": "mister", "mrs.": "missus", "ms.": "miz", "dr.": "doctor", "prof.": "professor", "st.": "saint",
    "vs.": "versus", "vs": "versus", "e.g.": "for example", "eg.": "for example", "i.e.": "that is",
    "etc.": "et cetera", "approx.": "approximately", "inc.": "incorporated", "ltd.": "limited", "co.": "company",
    "corp.": "corporation", "dept.": "department", "est.": "estimated", "min.": "minutes", "max.": "maximum",
    "fig.": "figure", "vol.": "volume", "ch.": "chapter", "sec.": "section", "pp.": "pages", "jr.": "junior",
    "sr.": "senior", "gov.": "governor", "sen.": "senator", "rep.": "representative", "gen.": "general",
    "a.m.": "ayemm", "p.m.": "peeyemm", "ph.d.": "P H D", "b.sc.": "B S C", "m.sc.": "M S C",
    "jan.": "January", "feb.": "February", "mar.": "March", "apr.": "April", "jun.": "June", "jul.": "July",
    "aug.": "August", "sep.": "September", "sept.": "September", "oct.": "October", "nov.": "November",
    "dec.": "December", "mon.": "Monday", "tue.": "Tuesday", "tues.": "Tuesday", "wed.": "Wednesday",
    "thu.": "Thursday", "thurs.": "Thursday", "fri.": "Friday", "sat.": "Saturday", "sun.": "Sunday",
    "w/": "with", "w/o": "without", "b/c": "because", "aka": "A K A",
}  # fmt: skip
ONLY_WITH_DOT_AND_CAPITAL = {
    "mar.",
    "jun.",
    "sun.",
    "sat.",
    "co.",
    "fig.",
    "gen.",
    "rep.",
    "st.",
    "ch.",
    "min.",
}
"""Also ordinary words or names: an abbreviation only when written with a capital letter."""

MAY_END_A_SENTENCE = {"etc.", "inc.", "ltd.", "co.", "corp.", "jr.", "sr.", "a.m.", "p.m.", "ph.d."}
"""Every other abbreviation is followed by more of the same sentence."""

RESPELLED = {
    "github": "GitHub", "gitlab": "git lab", "youtube": "YouTube", "linkedin": "linked in", "whatsapp": "whats app",
    "openai": "open AI", "chatgpt": "chat GPT", "deepseek": "deep seek", "huggingface": "hugging face",
    "pytorch": "pie torch", "numpy": "num pie", "pypi": "pie P I", "sqlite": "S Q lite", "mysql": "my S Q L",
    "postgresql": "postgres Q L", "postgres": "post gress", "nginx": "engine X", "kubectl": "cube control",
    "systemd": "system D", "ffmpeg": "F F mpeg", "readme": "read me", "json": "jason", "jsonl": "jason L",
    "yaml": "yammel", "toml": "tommel", "wav": "wave", "ios": "I O S", "macos": "mac O S", "ipados": "I pad O S",
    "vllm": "V L L M", "arxiv": "archive", "iphone": "I phone", "ipad": "I pad", "saas": "sass", "mlops": "M L ops",
    "devops": "dev ops", "airpods": "air pods", "macbook": "mac book", "regex": "rejex", "py": "pie", "txt": "text",
    "wifi": "why fye", "wi-fi": "why fye", "lora": "laura", "qlora": "Q laura", "langchain": "lang chain",
    "llamacpp": "llama C P P", "cpp": "C P P", "usd": "US dollars", "inr": "rupees", "eur": "euros",
}  # fmt: skip

SPELLED_OUT = set(
    [
        "ai",
        "api",
        "apis",
        "cpu",
        "gpu",
        "cpus",
        "gpus",
        "llm",
        "llms",
        "ssh",
        "url",
        "urls",
        "html",
        "css",
        "sql",
        "ui",
        "ux",
        "pdf",
        "usb",
        "tts",
        "asr",
        "ocr",
        "rss",
        "md",
        "js",
        "ts",
        "sh",
        "io",
        "uk",
        "http",
        "https",
        "aws",
        "gcp",
        "mcp",
        "cli",
        "sdk",
        "ide",
        "tv",
        "hr",
        "pr",
        "prs",
        "ml",
        "nlp",
        "rtx",
        "amd",
        "arm64",
        "id",
        "csv",
        "xml",
        "dns",
        "vpn",
        "ssd",
        "ssds",
        "nvme",
        "mp3",
        "mp4",
        "gguf",
        "ggml",
        "gpt",
        "rl",
        "sft",
        "dpo",
        "rag",
        "vm",
        "vms",
        "npm",
        "ios",
        "os",
        "ci",
        "cd",
        "qa",
        "ip",
        "tcp",
        "udp",
        "nse",
        "bse",
        "upi",
        "ipo",
        "etf",
        "etfs",
        "rbi",
        "sebi",
        "gdp",
    ]
)
"""Said letter by letter, however they are written."""

PHONEMES = {
    "ayemm": "ˌAˈɛm", "peeyemm": "pˌiˈɛm", "yammel": "jˈæməl", "tommel": "tˈɑməl", "rejex": "ɹˈɛʤɛks",
    "gress": "ɡɹˈɛs", "mpeg": "ˈɛmpˌɛɡ", "fye": "fˌI", "miz": "mˈɪz", "sass": "sˈæs",
    "Qwen": "kwˈɛn", "Kokoro": "kˈOkəɹˌO", "Claude": "klˈɔd", "Anthropic": "ænθɹˈɑpɪk", "Mistral": "mˌistɹˈɑl",
    "NVIDIA": "ɛnvˈɪdiə", "Nvidia": "ɛnvˈɪdiə", "CUDA": "kˈudə", "ONNX": "ˈɑnɪks", "Ollama": "Olˈɑmə",
    "Ubuntu": "ubˈuntu", "Kubernetes": "kˌubəɹnˈɛtiz", "Gemini": "ʤˈɛmənˌI", "Llama": "lˈɑmə", "llama": "lˈɑmə",
    "Zerodha": "zɪɹˈOdə", "Bengaluru": "bˈɛŋɡəlˌuɹu", "Mumbai": "mʊmbˈI", "Hyderabad": "hˈIdəɹəbˌɑd",
    "Diwali": "dɪwˈɑli", "Rupee": "ɹupˈi", "rupee": "ɹupˈi", "rupees": "ɹupˈiz", "lakh": "lˈæk", "crore": "kɹˈɔɹ",
    "lakhs": "lˈæks", "crores": "kɹˈɔɹz", "Sensex": "sˈɛnsɛks", "Hinglish": "hˈɪŋɡlɪʃ", "Modi": "mˈOdi", "Iyer": "ˈIəɹ",
}  # fmt: skip
"""In the alphabet of Kokoro's dictionary (misaki). The first lines are no words but helpers of the lists above."""

AS_LETTERS = {
    "ayemm": "A.M.", "peeyemm": "P.M.", "mpeg": "M peg", "rejex": "redge-ex", "NVIDIA": "En-vidia", "Nvidia": "En-vidia",
    "Qwen": "Kwen", "ONNX": "Onnix", "Ollama": "Oh-lahma", "Zerodha": "Zeero-dha", "crore": "kror", "crores": "krors",
    "Iyer": "Eye-er", "Suresh": "Sooresh", "Vikram": "Vickrum", "Sneha": "Snayha", "Venkatesh": "Venkataysh",
}  # fmt: skip
"""For a voice that reads letters (Phonon): how to write what it would say wrong, each tried by listening back."""

UNITS = {
    "b": ("byte", "bytes"), "kb": ("kilobyte", "kilobytes"), "mb": ("megabyte", "megabytes"),
    "gb": ("gigabyte", "gigabytes"), "tb": ("terabyte", "terabytes"), "mib": ("mebibyte", "mebibytes"),
    "gib": ("gibibyte", "gibibytes"), "hz": ("hertz", "hertz"), "khz": ("kilohertz", "kilohertz"),
    "mhz": ("megahertz", "megahertz"), "ghz": ("gigahertz", "gigahertz"), "ms": ("millisecond", "milliseconds"),
    "s": ("second", "seconds"), "sec": ("second", "seconds"), "min": ("minute", "minutes"), "h": ("hour", "hours"),
    "hr": ("hour", "hours"), "hrs": ("hour", "hours"), "kg": ("kilogram", "kilograms"), "g": ("gram", "grams"),
    "mg": ("milligram", "milligrams"), "km": ("kilometre", "kilometres"), "m": ("metre", "metres"),
    "cm": ("centimetre", "centimetres"), "mm": ("millimetre", "millimetres"), "l": ("litre", "litres"),
    "ml": ("millilitre", "millilitres"), "mw": ("megawatt", "megawatts"), "w": ("watt", "watts"),
    "kw": ("kilowatt", "kilowatts"), "kwh": ("kilowatt hour", "kilowatt hours"), "gw": ("gigawatt", "gigawatts"),
    "v": ("volt", "volts"), "mah": ("milliamp hour", "milliamp hours"), "°c": ("degree Celsius", "degrees Celsius"),
    "°f": ("degree Fahrenheit", "degrees Fahrenheit"), "°": ("degree", "degrees"),
    "km/h": ("kilometre per hour", "kilometres per hour"), "mph": ("mile per hour", "miles per hour"),
    "tok/s": ("token per second", "tokens per second"), "gb/s": ("gigabyte per second", "gigabytes per second"),
    "mb/s": ("megabyte per second", "megabytes per second"), "mbps": ("megabit per second", "megabits per second"),
    "gbps": ("gigabit per second", "gigabits per second"), "fps": ("frame per second", "frames per second"),
    "px": ("pixel", "pixels"), "dpi": ("dot per inch", "dots per inch"), "bps": ("basis point", "basis points"),
    "db": ("decibel", "decibels"), "lb": ("pound", "pounds"), "lbs": ("pound", "pounds"), "oz": ("ounce", "ounces"), "ft": ("foot", "feet"),
}  # fmt: skip
UNITS_ONLY_ATTACHED = {"b", "s", "m", "h", "g", "l", "v", "w"}
"""Single letters are units only when they touch the number: "5 m" may be anything, "5m" is a length."""

CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"), "£": ("pound", "pounds", "penny", "pence"),
    "€": ("euro", "euros", "cent", "cents"), "₹": ("rupee", "rupees", "paisa", "paise"), "¥": ("yen", "yen", "", ""),
}  # fmt: skip
SCALES = {
    "k": "thousand", "m": "million", "mn": "million", "b": "billion", "bn": "billion", "t": "trillion",
    "tn": "trillion", "cr": "crore", "l": "lakh",
}  # fmt: skip
SCALE_WORDS = {"thousand", "million", "billion", "trillion", "lakh", "lakhs", "crore", "crores"}
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
SIGNS = {
    "+": "plus", "-": "minus", "−": "minus", "~": "about", "≈": "about", "<": "less than", ">": "more than",
    "≤": "at most", "≥": "at least", "=": "equals", "×": "times", "&": "and", "%": "percent", "@": "at",
    "→": "to", "->": "to", "/": "or", "÷": "divided by", "±": "plus or minus", "§": "section", "°": "degrees",
}  # fmt: skip
SPECIAL = {
    "24/7": "twenty-four seven", "9/11": "nine eleven", "50/50": "fifty fifty", "1/2": "one half", "½": "one half",
    "1/3": "one third", "2/3": "two thirds", "1/4": "one quarter", "¼": "one quarter", "3/4": "three quarters",
    "¾": "three quarters", "and/or": "and or", "c++": "C plus plus", "c#": "C sharp", "a/b": "A B", "ci/cd": "CI CD",
}  # fmt: skip
