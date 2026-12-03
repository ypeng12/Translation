import re
from dataclasses import dataclass, field

# Informal reductions that machine translation handles poorly. Real contractions
# such as "can't" or "I'm" are meaningful and are never expanded.
INFORMAL = {"gonna": "going to", "wanna": "want to", "gotta": "got to", "kinda": "kind of",
            "sorta": "sort of", "lemme": "let me", "gimme": "give me", "dunno": "don't know"}
_INFORMAL = re.compile(r"(?<![\w'])(" + "|".join(INFORMAL) + r")(?![\w'])", re.IGNORECASE)

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate(
    "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
_WORD = "|".join(sorted([*_UNITS, *_TENS, *_SCALES], key=len, reverse=True))
_NUMBER = re.compile(
    rf"(?<![\w'-])(?:{_WORD})(?:(?:[\s-]+(?:and[\s]+)?)(?:{_WORD}))*(?![\w'])"
    r"(?!\s*-?\s*(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|th)\b)",
    re.IGNORECASE)


def _spoken_value(words):
    """Value of a spoken cardinal, or None if the words do not form a clean number."""
    total = current = 0
    previous = None
    for word in words:
        if word in _UNITS:
            if previous in _UNITS or (previous in _TENS and _UNITS[word] > 9) or word == "zero" and previous:
                return None
            current += _UNITS[word]
        elif word in _TENS:
            if previous in _UNITS or previous in _TENS:
                return None
            current += _TENS[word]
        else:
            scale = _SCALES[word]
            if previous is None or previous in _SCALES and scale >= _SCALES[previous]:
                return None
            if scale == 100:
                current = max(current, 1) * 100
            else:
                total += max(current, 1) * scale
                current = 0
        previous = word
    return total + current


def _digits(match):
    words = [w for w in re.split(r"[\s-]+", match[0].lower()) if w != "and"]
    # Lone small numbers ("one of them", "two") read better as words.
    if len(words) == 1 and words[0] in _UNITS:
        return match[0]
    value = _spoken_value(words)
    return match[0] if value is None else str(value)


def normalize_numbers(text):
    text = _NUMBER.sub(_digits, text)
    return re.sub(r"\b(\d[\d,.]*)\s+(?:per\s?cent|percent)\b", r"\1%", text, flags=re.IGNORECASE)


def normalize_informal(text):
    def expand(match):
        replacement = INFORMAL[match[0].lower()]
        return replacement.capitalize() if match[0][0].isupper() else replacement
    return _INFORMAL.sub(expand, text)


@dataclass
class TextProcessor:
    """Conservative rules: keep negation, names, and meaningful repeated words."""

    glossary: dict[str, str] = field(default_factory=dict)

    def process(self, text: str) -> str:
        text = text.replace("’", "'")
        text = re.sub(r"\b(?:u+m+|u+h+|erm)\b[, ]*", "", text, flags=re.IGNORECASE)
        # Only remove discourse fillers at the start, not 'I know you know him'.
        text = re.sub(r"^\s*(?:you know|i mean)\s*[,;:]\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\b([A-Za-z]+)\s+\1\b", lambda m: m[1] if m[1].lower()
                      in {"the", "a", "an", "i", "and", "to"} else m[0], text, flags=re.IGNORECASE)
        for alias, canonical in sorted(self.glossary.items(), key=lambda p: -len(p[0])):
            text = re.sub(r"(?<!\w)" + re.escape(alias) + r"(?!\w)",
                          lambda _, canonical=canonical: canonical, text, flags=re.IGNORECASE)
        text = normalize_informal(text)
        text = normalize_numbers(text)
        text = re.sub(r"\bi\b", "I", text)
        text = re.sub(r"\s+", " ", text).strip(" ,;:")
        text = re.sub(r"\s+([,.!?;:])", r"\1", text)
        if not re.search(r"\w", text):
            return ""
        text = text[0].upper() + text[1:]
        if text[-1] not in ".!?":
            text += "."
        return text


@dataclass
class SentenceBuffer:
    """Optional punctuation-based buffering of RAW ASR, before adding punctuation."""

    max_chars: int = 400
    pending: str = ""

    def push(self, text: str, final: bool = False) -> list[str]:
        self.pending = " ".join(filter(None, [self.pending, text.strip()]))
        output = []
        while match := re.search(r"[.!?](?:\s|$)", self.pending):
            end = match.start() + 1
            output.append(self.pending[:end].strip())
            self.pending = self.pending[end:].strip()
        if self.pending and (final or len(self.pending) >= self.max_chars):
            output.append(self.pending)
            self.pending = ""
        return output
