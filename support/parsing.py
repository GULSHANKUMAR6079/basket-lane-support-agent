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

# Monetary amount patterns.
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

# Intent patterns (English + Hinglish).
_TRACK_RE = re.compile(
    r"(?i)\b(?:"
    r"where\s+(?:is|'s)\s+(?:my\s+)?(?:order|parcel|package|delivery)"
    r"|track(?:ing)?|delivery\s+status|order\s+status|status\s+of"
    r"|when\s+will\s+(?:it|(?:my|the)\s+(?:order|parcel|package)(?:\s+BL[-\s]?\d{4,6})?|BL[-\s]?\d{4,6})\s+(?:arrive|be\s+delivered|deliver|reach|come)"
    r"|expected\s+delivery|eta\b|courier|shipped|out\s+for\s+delivery"
    r"|hasn'?t\s+arrived|haven'?t\s+received|not\s+(?:yet\s+)?(?:arrived|delivered|received)"
    r"|kahan\s+(?:hai|h|pahuncha|pahunchi|tak)|kaha\s+(?:hai|h|pahuncha|tak)"
    r"|kab\s+(?:aayega|ayega|milega|deliver|pahunchega)"
    r"|status\s+bata(?:o|iye|do)?|delivery\s+kab|abhi\s+tak\s+nahi\s+(?:aaya|aya|mila)"
    r"|parcel\s+kahan|order\s+kahan"
    r")\b"
)

_REFUND_RE = re.compile(
    r"(?i)\b(?:"
    r"refund|money\s+back|reimburse(?:ment)?"
    r"|return\s+(?:it|this|the|my|order|karna|kar\s+do|karo|please)"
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


def extract_refund_amount(text: str) -> AmountParseResult:
    """Extract an explicit refund amount from customer text, rejecting NaN, infinity, negatives, and conflicts."""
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
    """Classify a single customer message as 'refund', 'track', or 'unknown'."""
    if not text:
        return "unknown"
    has_refund = bool(_REFUND_RE.search(text))
    has_track = bool(_TRACK_RE.search(text))
    if has_refund:
        return "refund"
    if has_track:
        return "track"
    return "unknown"


def extract_refund_reason(user_messages: list[str]) -> str:
    """Derive a clean, safe refund reason string without echoing raw customer/injection text."""
    combined = " ".join(m for m in user_messages if m)
    for pattern, label in _REASON_RULES:
        if pattern.search(combined):
            return label
    return "Customer requested refund"
