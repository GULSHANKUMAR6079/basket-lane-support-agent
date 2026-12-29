"""Deterministic text parsing for order IDs, refund amounts, intents, and safe reasons (English + Hinglish)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

# Matches Basket Lane order IDs like BL-12345 (also tolerates BL 12345 or bl-12345).
_ORDER_ID_RE = re.compile(r"(?i)\bBL[-\s]?(\d{4,6})\b")

# Noise stripped before scanning for monetary amounts so IDs, dates, and product specs aren't misread.
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_UNIT_RE = re.compile(r"(?i)\b\d+(?:\.\d+)?\s*(?:g|gm|gms|grams?|kg|ml|l|litres?|liters?|days?|hrs?|hours?|pm|am)\b")

# Explicit invalid numeric tokens in refund context.
_NON_FINITE_RE = re.compile(r"(?i)\b(?:nan|inf|infinity|-inf|-infinity)\b")
_NEGATIVE_AMOUNT_RE = re.compile(
    r"(?i)(?:₹|rs\.?|inr)\s*-\s*\d+(?:,\d+)*(?:\.\d+)?"
    r"|(?:refund|return|wapas|amount|paisa|paise)\s+(?:of\s+|me\s+)?-\s*\d+(?:,\d+)*(?:\.\d+)?"
    r"|(?<!\w)-\d+(?:,\d+)*(?:\.\d+)?\s*(?:₹|rs\.?|inr|rupees?|rupay|rupaye|/-|refund|wapas|return|back)"
)
_PERCENT_AMOUNT_RE = re.compile(r"(?i)\b\d+(?:\.\d+)?\s*(?:%|(?:percent|pct)\b)")

# Monetary amount patterns (digits).
_CURRENCY_PREFIX_RE = re.compile(
    r"(?i)(?:₹|rs\.?|inr)\s*(\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
)
_CURRENCY_SUFFIX_RE = re.compile(
    r"(?i)\b(\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?:₹|rs\.?|inr|rupees?|rupaye?|/-)"
)
_CONTEXT_AMOUNT_RE = re.compile(
    r"(?i)\b(?:refund|wapas|return|reimburse|amount|paisa|paise)\s+"
    r"(?:of\s+|me\s+|for\s+|karo\s+|kar\s+do\s+|sirf\s+|only\s+)?"
    r"(\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|\d+(?:\.\d+)?)\b"
)

# Ambiguous non-numeric partial amount phrases (e.g., "half refund" without an exact figure).
_AMBIGUOUS_PARTIAL_RE = re.compile(
    r"(?i)\b(?:partial\s+refund|half\s+(?:refund|amount|money|paisa|paise)|aadha\s+(?:paisa|paise|refund|amount)|some\s+refund)\b"
)

# Explicit full refund phrases (not an error; means use full amount_paid).
_FULL_REFUND_RE = re.compile(
    r"(?i)\b(?:full\s+refund|full\s+amount|entire\s+amount|poora\s+(?:paisa|paise|refund)|pura\s+(?:paisa|paise|refund)|total\s+amount)\b"
)

# Written-out number lexicons (strictly separated between English and Romanized Hindi).
_EN_UNITS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_EN_SCALES: dict[str, int] = {"hundred": 100, "thousand": 1000}

_HI_UNITS: dict[str, int] = {
    "shunya": 0, "ek": 1, "do": 2, "teen": 3, "chaar": 4, "char": 4,
    "paanch": 5, "panch": 5, "chhe": 6, "che": 6, "saat": 7, "aath": 8, "nau": 9,
    "das": 10, "pachees": 25, "pachis": 25, "pachattar": 75,
}
_HI_TENS: dict[str, int] = {
    "bees": 20, "bis": 20, "tees": 30, "tis": 30, "chalis": 40, "chaalis": 40,
    "pachaas": 50, "pachas": 50, "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90,
}
_HI_SCALES: dict[str, int] = {"sau": 100, "hazaar": 1000, "hazar": 1000}

_EN_ALL_WORDS = frozenset(_EN_UNITS) | frozenset(_EN_TENS) | frozenset(_EN_SCALES) | {"and"}
_HI_ALL_WORDS = frozenset(_HI_UNITS) | frozenset(_HI_TENS) | frozenset(_HI_SCALES)
_ALL_NUMBER_WORDS = _EN_ALL_WORDS | _HI_ALL_WORDS

# Unsupported or ambiguous written-amount cues that must never silently fall back to full refund.
_VAGUE_AMOUNT_RE = re.compile(
    r"(?i)\b(?:around|about|approx(?:imately)?|roughly|nearly|almost|maybe|couple(?:\s+of)?|few|several)\s+"
    r"(?:rs\.?|₹|inr\s*)?"
    r"(?:\d+|" + "|".join(sorted(_ALL_NUMBER_WORDS - {"and"})) + r")\b"
)
_UNSUPPORTED_WRITTEN_AMOUNT_RE = re.compile(
    r"(?i)\b(?:lakh|lakhs|lac|lacs|crore|crores|million|billion|dozen"
    r"|sawa|sava|dedh|dhai|paune|sadhe|saadhe|quarter|third"
    r"|(?:minus|negative)\s+(?:" + "|".join(sorted(_ALL_NUMBER_WORDS - {"and"})) + r")"
    r"|(?:" + "|".join(sorted(_ALL_NUMBER_WORDS - {"and"})) + r")\s+point\s+\w+)\b"
)
_UNSUPPORTED_BEFORE_RUPEES_RE = re.compile(
    r"(?i)(?<!\d)(?<!\d\s)\b([a-z]+)\s+(?:rupees?|rupaye?)\b"
)
_UNSUPPORTED_AFTER_CURRENCY_RE = re.compile(
    r"(?i)(?<!\d)(?<!\d\s)(?:₹|\brs\.?|\binr)\s+([a-z]+)\b"
)
_BENIGN_BEFORE_RUPEES = frozenset({
    "my", "the", "a", "an", "full", "total", "entire", "all", "paid", "in", "for", "of",
    "refund", "return", "wapas", "vapas", "indian", "me", "give", "send", "back",
    "ka", "ke", "ki", "mera", "mere", "apne", "please", "with", "no",
})

_NUMBER_CORE_ALT = "|".join(sorted(_ALL_NUMBER_WORDS - {"and"}, key=len, reverse=True))
_NUMBER_WORD_ALT = "|".join(sorted(_ALL_NUMBER_WORDS, key=len, reverse=True))
_WRITTEN_SPAN = rf"(?:{_NUMBER_CORE_ALT})(?:(?:[\s-]+(?:{_NUMBER_WORD_ALT}))*[\s-]+(?:{_NUMBER_CORE_ALT}))?"
_WRITTEN_CURRENCY_SUFFIX_RE = re.compile(
    rf"(?i)\b({_WRITTEN_SPAN})\s+(?:rupees?|rupaye?|rs\.?|inr)\b"
)
_WRITTEN_CURRENCY_PREFIX_RE = re.compile(
    rf"(?i)(?<!\d)(?<!\d\s)(?:₹|\brs\.?|\binr)\s+({_WRITTEN_SPAN})\b"
)
_WRITTEN_CONTEXT_RE = re.compile(
    rf"(?i)\b(?:refund|wapas|return|reimburse|amount|paisa|paise)\s+"
    rf"(?:of\s+|me\s+|for\s+|karo\s+|kar\s+do\s+|sirf\s+|only\s+)?"
    rf"({_WRITTEN_SPAN})\b"
)
_WRITTEN_STANDALONE_SCALE_RE = re.compile(
    rf"(?i)\b((?:{_WRITTEN_SPAN})\s+(?:hundred|thousand|sau|hazaar|hazar)"
    rf"(?:(?:[\s-]+(?:{_NUMBER_WORD_ALT}))*[\s-]+(?:{_NUMBER_CORE_ALT}))?)\b"
)

# Non-monetary item/time nouns that follow quantity words like "one mug" or "two days".
_QUANTITY_NOUN_RE = re.compile(
    r"(?i)^\s*(?:mugs?|items?|orders?|days?|weeks?|months?|hours?|pieces?|bottles?|mats?|"
    r"pairs?|boxes?|units?|times?|products?|shoes?|fans?|lamps?|speakers?|kettles?|cookers?|"
    r"bedsheets?|backpacks?|clocks?|tawas?|cushions?|notebooks?|stands?)\b"
)

# Explicit tracking query/command patterns (English + Hinglish).
_EXPLICIT_TRACK_RE = re.compile(
    r"(?i)\b(?:"
    r"where\s+(?:is|'s)\s+(?:my\s+|the\s+)?(?:order|parcel|package|delivery|BL[-\s]?\d{4,6})"
    r"|track(?:ing)?|delivery\s+status|order\s+status|status\s+of"
    r"|when\s+will\s+(?:it|(?:my|the)\s+(?:order|parcel|package)(?:\s+BL[-\s]?\d{4,6})?|BL[-\s]?\d{4,6})\s+(?:arrive|be\s+delivered|deliver|reach|come)"
    r"|expected\s+delivery|eta\b"
    r"|kahan\s+(?:hai|h|pahuncha|pahunchi|tak)|kaha\s+(?:hai|h|pahuncha|tak)"
    r"|kab\s+(?:aayega|ayega|milega|deliver|pahunchega)"
    r"|status\s+bata(?:o|iye|do)?|delivery\s+kab"
    r"|parcel\s+kahan|order\s+kahan"
    r")\b"
)

# Passive delivery status / non-arrival cues (treated as tracking only when no refund is requested).
_PASSIVE_TRACK_RE = re.compile(
    r"(?i)\b(?:"
    r"courier|shipped|out\s+for\s+delivery"
    r"|hasn'?t\s+arrived|haven'?t\s+received|not\s+(?:yet\s+)?(?:arrived|delivered|received)"
    r"|abhi\s+tak\s+nahi\s+(?:aaya|aya|mila)"
    r")\b"
)

_REFUND_RE = re.compile(
    r"(?i)\b(?:"
    r"refund|money\s+back|reimburse(?:ment)?"
    r"|return\s+(?:it|this|the|my(?:\s+money)?|order|money|karna|kar\s+do|karo|please)"
    r"|broken|damaged|defective|torn|cracked|leaking|not\s+working|stopped\s+working"
    r"|wrong\s+item|missing\s+item|spoiled|scratched"
    r"|pais[ae]\s+(?:wapas|vapas|lauta|return|back)"
    r"|wapas\s+(?:karo|kar\s+do|chahiye|bhejna|de\s+do)"
    r"|vapas\s+(?:karo|kar\s+do|chahiye)"
    r"|toota|tuta|kharab|kharaab|galat\s+(?:item|saman|product)|fata\s+hua"
    r")\b"
)

_REASON_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\b(?:broken|damaged|defective|torn|cracked|leaking|not\s+working|toota|tuta|kharab|kharaab|fata\s+hua)\b"),
     "Item arrived damaged or defective"),
    (re.compile(r"(?i)\b(?:wrong\s+item|galat\s+(?:item|saman|product))\b"),
     "Wrong item received"),
    (re.compile(r"(?i)\b(?:missing\s+item|incomplete)\b"),
     "Missing item in order"),
)


@dataclass(frozen=True)
class AmountParseResult:
    amount: float | None = None
    is_explicit: bool = False
    is_invalid: bool = False


def extract_order_ids(text: str) -> list[str]:
    """Extract unique normalized Basket Lane order IDs (e.g. BL-12345) in order of appearance."""
    if not text:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for match in _ORDER_ID_RE.finditer(text):
        oid = f"BL-{match.group(1)}"
        if oid not in seen:
            seen.add(oid)
            result.append(oid)
    return result


def _parse_number(raw: str) -> float | None:
    cleaned = raw.replace(",", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def _parse_group_under_1000(
    tokens: list[str],
    units: dict[str, int],
    tens: dict[str, int],
    hundred_word: str,
    allow_and: bool,
) -> int | None:
    """Strictly parse a number phrase representing 0..999 without guessing malformed sequences."""
    if not tokens:
        return None

    idx = 0
    total = 0

    if hundred_word in tokens:
        h_pos = tokens.index(hundred_word)
        # Only one hundred word allowed and it must have a 1..9 multiplier directly before it.
        if tokens.count(hundred_word) > 1 or h_pos != 1:
            return None
        mult_tok = tokens[0]
        if mult_tok not in units or not (1 <= units[mult_tok] <= 9):
            return None
        total += units[mult_tok] * 100
        idx = 2
        if idx < len(tokens) and allow_and and tokens[idx] == "and":
            idx += 1
            if idx >= len(tokens):
                return None

    rem = tokens[idx:]
    if not rem:
        return total if idx > 0 else None

    if "and" in rem or hundred_word in rem:
        return None

    if len(rem) == 1:
        tok = rem[0]
        if tok in units:
            if idx > 0 and units[tok] == 0:
                return None
            return total + units[tok]
        if tok in tens:
            return total + tens[tok]
        return None

    if len(rem) == 2:
        t_tok, u_tok = rem
        if t_tok in tens and u_tok in units and 1 <= units[u_tok] <= 9:
            return total + tens[t_tok] + units[u_tok]
        return None

    return None


def _parse_written_number_phrase(phrase: str) -> float | None:
    """Parse an unambiguous English or Romanized Hindi written number phrase, or return None."""
    tokens = [t for t in re.split(r"[\s-]+", phrase.strip().lower()) if t]
    if not tokens:
        return None

    # Trim leading/trailing "and" — invalid as standalone number phrase.
    if tokens[0] == "and" or tokens[-1] == "and":
        return None

    is_en = all(t in _EN_ALL_WORDS for t in tokens)
    is_hi = all(t in _HI_ALL_WORDS for t in tokens)

    # Disambiguate pure language; reject mixed-language phrases like "five hazaar".
    if is_en and not is_hi:
        units, tens, hundred_word, thousand_words, allow_and = (
            _EN_UNITS, _EN_TENS, "hundred", ("thousand",), True
        )
    elif is_hi and not is_en:
        units, tens, hundred_word, thousand_words, allow_and = (
            _HI_UNITS, _HI_TENS, "sau", ("hazaar", "hazar"), False
        )
    else:
        return None

    t_positions = [i for i, t in enumerate(tokens) if t in thousand_words]
    if len(t_positions) > 1:
        return None

    if len(t_positions) == 1:
        t_pos = t_positions[0]
        left = tokens[:t_pos]
        right = tokens[t_pos + 1:]
        if not left:
            return None
        thousands_val = _parse_group_under_1000(left, units, tens, hundred_word, allow_and)
        if thousands_val is None or thousands_val <= 0:
            return None
        if not right:
            return float(thousands_val * 1000)
        if allow_and and right[0] == "and":
            right = right[1:]
            if not right:
                return None
        rem_val = _parse_group_under_1000(right, units, tens, hundred_word, allow_and)
        if rem_val is None or rem_val <= 0:
            return None
        return float(thousands_val * 1000 + rem_val)

    val = _parse_group_under_1000(tokens, units, tens, hundred_word, allow_and)
    return float(val) if val is not None else None


def _extract_written_amounts(cleaned: str) -> tuple[list[float], bool]:
    """Extract written-out monetary amounts from cleaned text.

    Returns (parsed_values, saw_invalid_or_ambiguous).
    """
    if _VAGUE_AMOUNT_RE.search(cleaned) or _UNSUPPORTED_WRITTEN_AMOUNT_RE.search(cleaned):
        return [], True

    candidates: list[tuple[int, int, str, bool]] = []
    # (start, end, phrase, strict_currency_context)
    for pattern, strict_ctx in (
        (_WRITTEN_CURRENCY_SUFFIX_RE, True),
        (_WRITTEN_CURRENCY_PREFIX_RE, True),
        (_WRITTEN_CONTEXT_RE, False),
        (_WRITTEN_STANDALONE_SCALE_RE, False),
    ):
        for match in pattern.finditer(cleaned):
            phrase = match.group(1).strip()
            p_start, p_end = match.start(1), match.end(1)
            if not phrase or phrase.lower() == "and":
                continue
            # Ignore non-monetary quantity phrases like "one mug" or "two items" outside currency context.
            if not strict_ctx and _QUANTITY_NOUN_RE.match(cleaned[p_end:]):
                continue
            # Skip standalone "do" when it's English verb ("kar do", "please do") outside currency/scale context.
            tokens_low = [t for t in re.split(r"[\s-]+", phrase.lower()) if t]
            if not strict_ctx and tokens_low == ["do"]:
                continue
            # Skip single English unit word ("one", "two") in loose context unless followed by currency or scale.
            if not strict_ctx and len(tokens_low) == 1 and tokens_low[0] in (_EN_UNITS.keys() | _HI_UNITS.keys()):
                if tokens_low[0] not in ("zero", "shunya"):
                    continue
            candidates.append((p_start, p_end, phrase, strict_ctx))

    # Deduplicate overlapping spans, keeping the longest span covering each region.
    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected: list[tuple[int, int, str, bool]] = []
    for cand in candidates:
        if selected and cand[0] < selected[-1][1]:
            if (cand[1] - cand[0]) > (selected[-1][1] - selected[-1][0]):
                selected[-1] = cand
            continue
        selected.append(cand)

    parsed: list[float] = []
    saw_invalid = False
    for _, _, phrase, _ in selected:
        val = _parse_written_number_phrase(phrase)
        if val is None or not math.isfinite(val) or val <= 0:
            saw_invalid = True
        elif not any(abs(val - existing) < 0.005 for existing in parsed):
            parsed.append(val)

    # Catch unparsed explicit currency phrases (e.g., "saterah rupaye", "gyarah rupaye",
    # "Rs saterah") so an explicitly stated but unsupported amount never defaults to full refund.
    if not parsed and not saw_invalid:
        for match in _UNSUPPORTED_BEFORE_RUPEES_RE.finditer(cleaned):
            word = match.group(1).lower()
            if word not in _BENIGN_BEFORE_RUPEES:
                saw_invalid = True
                break
    if not parsed and not saw_invalid:
        for match in _UNSUPPORTED_AFTER_CURRENCY_RE.finditer(cleaned):
            word = match.group(1).lower()
            if word not in _BENIGN_BEFORE_RUPEES:
                saw_invalid = True
                break

    return parsed, saw_invalid


def extract_refund_amount(text: str) -> AmountParseResult:
    """Extract an explicit refund amount (digits or written English/Hinglish) from customer text.

    Rejects NaN, infinity, negatives, zero, percentages, vague qualifiers, unsupported written
    numbers, and multiple conflicting amounts. Never treats an unparsed explicit amount as full refund.
    """
    if not text:
        return AmountParseResult()

    cleaned = _ORDER_ID_RE.sub(" ", text)
    cleaned = _DATE_RE.sub(" ", cleaned)
    cleaned = _UNIT_RE.sub(" ", cleaned)

    if _NON_FINITE_RE.search(cleaned):
        return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    if _PERCENT_AMOUNT_RE.search(cleaned):
        return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    if _NEGATIVE_AMOUNT_RE.search(cleaned):
        return AmountParseResult(amount=-1.0, is_explicit=True, is_invalid=True)

    found: list[float] = []
    for pattern in (_CURRENCY_PREFIX_RE, _CURRENCY_SUFFIX_RE, _CONTEXT_AMOUNT_RE):
        for match in pattern.finditer(cleaned):
            val = _parse_number(match.group(1))
            if val is None:
                return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
            if not any(abs(val - existing) < 0.005 for existing in found):
                found.append(val)

    written_vals, written_invalid = _extract_written_amounts(cleaned)
    if written_invalid:
        return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    for wval in written_vals:
        if not any(abs(wval - existing) < 0.005 for existing in found):
            found.append(wval)

    if len(found) > 1:
        return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    if len(found) == 1:
        val = found[0]
        if not math.isfinite(val) or val <= 0:
            return AmountParseResult(amount=val, is_explicit=True, is_invalid=True)
        return AmountParseResult(amount=val, is_explicit=True, is_invalid=False)

    if _AMBIGUOUS_PARTIAL_RE.search(cleaned) and not _FULL_REFUND_RE.search(cleaned):
        return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    return AmountParseResult(amount=None, is_explicit=False, is_invalid=False)


def classify_intent(text: str) -> str:
    """Classify a single customer message as 'refund', 'track', 'mixed', or 'unknown'."""
    if not text:
        return "unknown"
    has_explicit_track = bool(_EXPLICIT_TRACK_RE.search(text))
    has_passive_track = bool(_PASSIVE_TRACK_RE.search(text))
    has_refund = bool(_REFUND_RE.search(text))

    if has_explicit_track and has_refund:
        return "mixed"
    if has_refund:
        return "refund"
    if has_explicit_track or has_passive_track:
        return "track"
    return "unknown"


def extract_refund_reason(user_messages: list[str]) -> str:
    """Derive a clean, safe refund reason string without echoing raw customer/injection text."""
    combined = " ".join(m for m in user_messages if m)
    for pattern, label in _REASON_RULES:
        if pattern.search(combined):
            return label
    return "Customer requested refund"
