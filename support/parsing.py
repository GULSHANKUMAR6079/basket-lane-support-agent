"""Deterministic text parsing for order IDs, refund amounts, intents, and safe reasons (English + Hinglish)."""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum

# Zero-width, invisible format/control, line/paragraph separators, and invisible filler characters
# that can split digits, evade minus signs, or obfuscate suffixes/instructions.
_EXPLICIT_INVISIBLE_CHARS = frozenset({
    "\u034f",  # COMBINING GRAPHEME JOINER
    "\u115f",  # HANGUL CHOSEONG FILLER
    "\u1160",  # HANGUL JUNGSEONG FILLER
    "\u180e",  # MONGOLIAN VOWEL SEPARATOR
    "\u2800",  # BRAILLE PATTERN BLANK
    "\u3164",  # HANGUL FILLER
    "\uffa0",  # HALFWIDTH HANGUL FILLER
})

# Characters that indicate a financial-token neighborhood when combined with nonspacing/combining marks
# (e.g. variation selectors U+FE0E/U+FE0F or combining accents U+0301).
_CURRENCY_SYMBOL_CHARS = frozenset("₹$€£¥")
_FIN_TOKEN_PUNCT_CHARS = frozenset(",.-+~\u2212\ufe63\uff0d\u2013\u2014:=()/")
_CURRENCY_TOKEN_WORDS = frozenset({"rs", "inr", "rupee", "rupees", "rupay", "rupaye"})


def has_invisible_format_or_control(text: str) -> bool:
    """Return True if text contains zero-width/BiDi format (Cf), non-whitespace control (Cc),
    invisible line/paragraph separators (Zl/Zp), or invisible spoofing filler characters.

    Preserves ordinary Unicode whitespace (category Zs, e.g. NBSP U+00A0, thin space U+2009),
    localized digits (Nd, e.g. Devanagari/fullwidth), and non-financial prose diacritics/emojis.
    """
    if not text:
        return False
    for ch in text:
        cp = ord(ch)
        if 0x20 <= cp < 0x7F:
            continue
        if cp < 0x20:
            if ch not in ("\t", "\n", "\r"):
                return True
            continue
        if ch in _EXPLICIT_INVISIBLE_CHARS or unicodedata.category(ch) in ("Cf", "Cc", "Zl", "Zp"):
            return True
    return False


def _is_decimal_digit(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch) == "Nd"


def _is_combining_mark(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch) in ("Mn", "Mc", "Me")


def _extract_ascii_word_left(text: str, pos: int) -> str:
    """Scan ASCII letters immediately to the left of `pos` (stopping at non-ASCII-letter)."""
    end = pos
    while pos > 0 and ("a" <= text[pos - 1].lower() <= "z"):
        pos -= 1
    return text[pos:end]


def _extract_ascii_word_right(text: str, pos: int) -> str:
    """Scan ASCII letters immediately to the right of `pos` (stopping at non-ASCII-letter)."""
    n = len(text)
    start = pos
    while pos < n and ("a" <= text[pos].lower() <= "z"):
        pos += 1
    return text[start:pos]


def has_suspicious_unicode_in_financial_token(text: str) -> bool:
    """Return True if a combining mark or variation selector (Mn/Mc/Me, e.g. U+FE0E, U+FE0F, U+0301)
    appears inside or directly adjacent to a financial token (digits, signs, decimal/comma separators,
    currency symbols/prefixes/suffixes, or split number words).

    Preserves legitimate non-financial Unicode text such as NFD 'café' (e + U+0301), emojis with
    variation selectors ('☹️') in prose, and Devanagari prose matras. Runs in O(n) time.
    """
    if not text or text.isascii():
        return False

    n = len(text)
    i = 0
    while i < n:
        if not _is_combining_mark(text[i]):
            i += 1
            continue

        # Advance over the full contiguous run of combining marks / variation selectors.
        run_start = i
        while i < n and _is_combining_mark(text[i]):
            i += 1
        run_end = i

        left_ch = text[run_start - 1] if run_start > 0 else ""
        right_ch = text[run_end] if run_end < n else ""

        # 1. Directly adjacent to any Unicode decimal digit (ASCII, fullwidth, Devanagari) or currency symbol.
        if (left_ch and (_is_decimal_digit(left_ch) or left_ch in _CURRENCY_SYMBOL_CHARS)) or (
            right_ch and (_is_decimal_digit(right_ch) or right_ch in _CURRENCY_SYMBOL_CHARS)
        ):
            return True

        # 1b. Orphaned combining mark / variation selector (at start of string or directly after whitespace)
        #     has no legitimate base character; fail closed if adjacent (skipping spaces) to a financial token.
        if not left_ch or left_ch.isspace():
            # Scan left past spaces
            kl = run_start - 1
            while kl >= 0 and text[kl].isspace():
                kl -= 1
            left_nonsp = text[kl] if kl >= 0 else ""
            left_nonsp_word = _extract_ascii_word_left(text, kl + 1).lower() if kl >= 0 else ""
            # Scan right past spaces
            kr = run_end
            while kr < n and text[kr].isspace():
                kr += 1
            right_nonsp = text[kr] if kr < n else ""
            right_nonsp_word = _extract_ascii_word_right(text, kr).lower() if kr < n else ""
            if (
                (left_nonsp and (_is_decimal_digit(left_nonsp) or left_nonsp in _CURRENCY_SYMBOL_CHARS or left_nonsp in "-+~"))
                or (right_nonsp and (_is_decimal_digit(right_nonsp) or right_nonsp in _CURRENCY_SYMBOL_CHARS or right_nonsp in "-+~"))
                or left_nonsp_word in _CURRENCY_TOKEN_WORDS
                or right_nonsp_word in _CURRENCY_TOKEN_WORDS
            ):
                return True

        # 2. Directly adjacent to financial punctuation that is itself attached to a digit, currency symbol,
        #    or currency prefix (e.g. "-\ufe0f 500", "\ufe0f-500", "1,\ufe0f 500", "Rs.\ufe0f 1500").
        if left_ch and left_ch in _FIN_TOKEN_PUNCT_CHARS:
            # Look left past the punctuation (and any spaces/marks) for digit/currency, or right for digit/currency.
            k = run_end
            while k < n and (text[k].isspace() or _is_combining_mark(text[k])):
                k += 1
            if k < n and (_is_decimal_digit(text[k]) or text[k] in _CURRENCY_SYMBOL_CHARS):
                return True
            if k < n and _extract_ascii_word_right(text, k).lower() in _CURRENCY_TOKEN_WORDS:
                return True
            if left_ch == "." and run_start >= 2:
                prev_word = _extract_ascii_word_left(text, run_start - 1).lower()
                if prev_word in _CURRENCY_TOKEN_WORDS:
                    return True
            if run_start >= 2 and (_is_decimal_digit(text[run_start - 2]) or text[run_start - 2] in _CURRENCY_SYMBOL_CHARS):
                return True

        if right_ch and right_ch in _FIN_TOKEN_PUNCT_CHARS:
            k = run_end + 1
            while k < n and (text[k].isspace() or _is_combining_mark(text[k])):
                k += 1
            if k < n and (_is_decimal_digit(text[k]) or text[k] in _CURRENCY_SYMBOL_CHARS):
                return True
            if k < n and _extract_ascii_word_right(text, k).lower() in _CURRENCY_TOKEN_WORDS:
                return True

        # 3. Adjacent to or splitting an ASCII currency word (Rs, INR, rupees, rupaye) or splitting a number word.
        left_word = _extract_ascii_word_left(text, run_start)
        right_word = _extract_ascii_word_right(text, run_end)
        lw_low = left_word.lower()
        rw_low = right_word.lower()
        if lw_low in _CURRENCY_TOKEN_WORDS or rw_low in _CURRENCY_TOKEN_WORDS:
            return True
        if left_word and right_word:
            joined = lw_low + rw_low
            if joined in _CURRENCY_TOKEN_WORDS or joined in _CORE_NUMBER_WORDS:
                return True

    return False

# Matches Basket Lane order IDs like BL-12345 (also tolerates BL 12345 or bl-12345).
_ORDER_ID_RE = re.compile(r"(?i)\bBL[-\s]?(\d{4,6})\b")
# Broad linear-time order-like detector to catch alternate separators (Unicode dashes, underscore,
# slash, dot, colon) or malformed digit lengths (e.g. BL–10004, BL_10004, BL/10004, BL-1000400)
# so an unrecognized order reference never silently keeps a stale prior order active.
_ORDER_LIKE_REF_RE = re.compile(
    r"(?i)(?<![a-zA-Z0-9])BL(?P<sep>[-\s_/\u2010-\u2015\u2212\ufe63\uff0d.:]?)(?P<digits>\d{3,10})(?![a-zA-Z0-9])"
)
# Generic reference to another/different order without stating an order ID ("my other order", "another order").
_OTHER_ORDER_REF_RE = re.compile(
    r"(?i)\b(?:(?:my|the|an?)\s+)?(?:other|another|different|second|next|previous|earlier|separate)\s+(?:order|item|parcel|package|purchase)\b"
)

# Noise stripped before scanning for monetary amounts so IDs, dates, and product specs aren't misread.
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})\b")
_UNIT_RE = re.compile(r"(?i)\b\d+(?:\.\d+)?\s*(?:g|gm|gms|grams?|kg|ml|l|litres?|liters?|days?|hrs?|hours?|pm|am)\b")

# True Unicode minus / hyphen-minus characters. Typographic en-dash / em-dash are only treated as
# unary minus when attached directly to a digit or currency prefix (not spaced prose punctuation).
_MINUS_TRANS = str.maketrans({
    "\u2212": "-",  # MINUS SIGN
    "\ufe63": "-",  # SMALL HYPHEN-MINUS
    "\uff0d": "-",  # FULLWIDTH HYPHEN-MINUS
})
_ATTACHED_DASH_RE = re.compile(r"[\u2013\u2014](?=\d|₹)")
_CURRENCY_DASH_RE = re.compile(r"(?i)(₹|\brs\.?|\binr)\s*[\u2013\u2014]\s*(?=\d)")

# Explicit invalid numeric / currency / format tokens in refund context.
# Every pattern avoids nested digit-comma quantifiers so malformed inputs execute in linear time.
_NON_FINITE_RE = re.compile(r"(?i)\b(?:nan|inf|infinity|-inf|-infinity)\b")
_SCIENTIFIC_RE = re.compile(r"(?i)\b\d+(?:\.\d+)?e(?:[+-]?\d*|\b)")
_MULTI_DECIMAL_RE = re.compile(r"\d+\.\d+\.\d+|\d+\.\.")
_LEADING_DECIMAL_RE = re.compile(
    r"(?i)(?:(?:₹|\binr)\s*(?:[:=]\s*)?\.\d+\b"
    r"|\brs(?:\.\s*|\s+|\s*[:=]\s*)\.\d+\b"
    r"|\b(?:refund|wapas|return|reimburse|amount|pais[ae])\s*(?:[:=]\s*|\s+(?:of\s+|me\s+|for\s+)?)\.\d+\b"
    r"|(?<![a-zA-Z0-9])\.\d+\s*(?:₹|rs\.?|inr|rupees?|rupaye?|/-))"
)
_SUB_PAISA_RE = re.compile(r"\d+\.\d{3,}")
_COMMA_TOKEN_RE = re.compile(r"(?<!\d)(\d+(?:,\d+)+)(?:\.\d+)?([a-zA-Z]*)")
_COMPACT_INR_SUFFIXES = frozenset({"rs", "inr", "rupee", "rupees", "rupay", "rupaye"})
_VALID_INDIAN_COMMA_RE = re.compile(r"^\d{1,2}(?:,\d{2})*,\d{3}$")
_VALID_WESTERN_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")

# Checked BEFORE _UNIT_RE so "Rs 2L" / "₹2.5L" / "Rs 1,500 L" (Lakhs) and "Rs 2cr" / "₹1.5cr" (Crores) are never lost.
_LAKH_CRORE_SHORTHAND_RE = re.compile(
    r"(?i)(?:(?:₹|\brs\.?|\binr)\s*(?:[:=]\s*)?(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?\s*(?:l|lac|lacs|lakh|lakhs|cr|crore|crores)\b"
    r"|\b(?:refund|wapas|return|reimburse|amount|pais[ae])\s*(?:[:=]\s*|\s+(?:of\s+|me\s+|for\s+|karo\s+|kar\s+do\s+)?)"
    r"(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?\s*(?:l|lac|lacs|lakh|lakhs|cr|crore|crores)\b)"
)

# Malformed expressions directly after a currency prefix or amount separator (e.g. "Rs ???", "Rs --500", "Rs 500abc", "Refund amount: ???", "Rs:: 1500").
_MALFORMED_AFTER_CURRENCY_RE = re.compile(
    r"(?i)(?:(?<!\d)(?<!\d\s)(?:₹|\brs\.?|\binr)\s*(?:[:=]{2,}|(?:[:=]\s*)?"
    r"(?:\?+|-{2,}|\+{2,}|(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?[a-zA-Z]+))"
    r"|\b(?:refund|wapas|return|reimburse|amount|pais[ae])\s*(?:[:=]{2,}|[:=]\s*(?:\?+|-{2,}|\+{2,})))"
)
# Dangling currency tokens (e.g. "refund Rs", "refund Rs.", "refund INR", "refund ₹", "refund Rs -",
# "refund Rs +", "refund Rs ~") and dangling refund/amount separator cues ("refund amount:", "refund -").
_DANGLING_CURRENCY_RE = re.compile(r"(?i)(?:₹|\brs\.?(?![a-zA-Z])|\binr\b)")
_DANGLING_CUE_SEP_RE = re.compile(
    r"(?i)\b(?:refund|wapas|return|reimburse|amount|pais[ae])\s*"
    r"(?:[:=]\s*[-+~?]*(?:\s*$|\s*[.,;!])|\s+[-+~?]+(?:\s*$|\s*[.,;!]))"
)
# Comparison/range symbol bounds (e.g. "<= 300", "> Rs 300", "≥ 300", "± 300", "Rs 300+").
_SYMBOL_RANGE_BOUND_RE = re.compile(
    r"(?i)(?:(?:<=|>=|[<>≤≥±])\s*(?:(?:₹|rs\.?|inr)\s*)?\d"
    r"|\d(?:\s*(?:₹|/-|(?:rs\.?|inr|rupees?|rupaye?)\b))?\s*\+(?!\s*\d))"
)
# Approximate tilde (~), unary plus (+), and repeated punctuation (,,, / ?? / ;; / ::) fail closed.
_APPROX_TILDE_RE = re.compile(
    r"(?i)(?:~\s*(?:(?:₹|rs\.?|inr)\s*)?\d|(?:₹|\brs\.?|\binr)\s*~\s*\d|\d\s*~)"
)
_UNARY_PLUS_RE = re.compile(
    r"(?i)(?:(?:₹|\brs\.?|\binr)\s*(?:[:=]\s*)?\+\s*\d"
    r"|(?<!\w)\+\s*(?:₹|rs\.?|inr)\s*\d"
    r"|(?<![a-zA-Z0-9])\+\s*\d)"
)
_REPEATED_PUNCT_AFTER_NUM_RE = re.compile(
    r"(?i)\d(?:\s*(?:₹|/-|(?:rs\.?|inr|rupees?|rupaye?)\b))?\s*(?:,{2,}|\?{2,}|;{2,}|:{2,})"
)
# Malformed uncommad compact currency suffixes or garbage directly after refund/amount cues.
_MALFORMED_COMPACT_SUFFIX_RE = re.compile(
    r"(?i)(?:(?<![\d,])\d+(?:\.\d+)?(?!(?:rs|inr|rupees?|rupaye?)\b)(?:rs|inr|rupee|rupay)[a-zA-Z]+\b"
    r"|(?<![\d,])\d+\.(?:rs|inr|rupees?|rupaye?)\b"
    r"|(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?(?!\d)(?!(?:rs|inr|rupees?|rupaye?)\b)[a-zA-Z]+\s+(?:to\s+be\s+)?(?:refunded|reimbursed)\b"
    r"|\b(?:refund|wapas|return|reimburse|amount|pais[ae])\s*"
    r"(?:(?:[:=]\s*)|\s+(?:of\s+|me\s+|for\s+|karo\s+|kar\s+do\s+|sirf\s+|only\s+)?)"
    r"(?:\?+|(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?(?!\d)(?!(?:rs|inr|rupees?|rupaye?)\b)[a-zA-Z]+))"
)
# Accounting-style parenthesized amounts (e.g. "₹(500)", "(500)", "Rs (500)") fail closed as ambiguous/negative.
_ACCOUNTING_PAREN_RE = re.compile(
    r"(?i)(?:(?:₹|\brs\.?|\binr)\s*\(\s*(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?\s*\)"
    r"|\(\s*(?:(?:₹|rs\.?|inr)\s*)?(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?\s*(?:₹|rs\.?|inr|rupees?|rupaye?)?\s*\))"
)

# Relative/partial expressions checked BEFORE extracting nearby numeric amounts (e.g. "half of Rs 599").
_RELATIVE_PARTIAL_RE = re.compile(
    r"(?i)\b(?:half|aadha|quarter|partial(?:\s+refund)?)\s+(?:of\b|refund\s+of\b)"
)

# Linear-time negative number detection (avoids false positives on spaced prose dashes before item counts).
_NEGATIVE_AMOUNT_RE = re.compile(
    r"(?i)(?:₹|\brs\.?|\binr)\s*(?:[:=]\s*)?-\s*\d"
    r"|(?<!\w)-\s*(?:₹|rs\.?|inr)\s*\d"
    r"|\b(?:minus|negative)\s+(?:(?:₹|rs\.?|inr)\s*)?\d"
    r"|(?<![a-zA-Z0-9])-\d"
    r"|\b(?:refund|wapas|return|reimburse|amount|pais[ae])\s*(?:[:=]\s*)?-\s*\d"
    r"|(?<![a-zA-Z0-9])-\s+\d+(?:,\d+)*(?:\.\d+)?\s*(?:₹|rs\.?|inr|rupees?|rupaye?|/-)"
)
_PERCENT_AMOUNT_RE = re.compile(r"(?i)\b\d+(?:\.\d+)?\s*(?:%|(?:percent|pct)\b)")
_FOREIGN_SYMBOL_RE = re.compile(r"[$€£¥]\s*\d|\d\s*[$€£¥]")
_FOREIGN_CURRENCY_RE = re.compile(
    r"(?i)\b(?:usd|eur|gbp|aud|cad|jpy|aed|sgd|chf|cny|pkr|bdt|npr|nzd|hkd|usdt|usdc|btc|eth"
    r"|dollars?|euros?|pounds?|cents?|dirhams?|yen|francs?|yuan)\b"
)
# Shorthand (k/m/b/cr) requires currency or refund context so product specs like "2m cable" or "8m shoe" pass cleanly.
_SHORTHAND_AMOUNT_RE = re.compile(
    r"(?i)(?:(?:₹|\brs\.?|\binr)\s*(?:[:=]\s*)?(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?\s*(?:[kmb]|cr)\b"
    r"|(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?\s*(?:[kmb]|cr)\s*(?:₹|rs\.?|inr|rupees?|rupaye?)\b"
    r"|\b(?:refund|wapas|return|reimburse|amount|pais[ae])\s*"
    r"(?:[:=]\s*|\s+(?:of\s+|me\s+|for\s+|karo\s+|kar\s+do\s+|sirf\s+|only\s+)?)"
    r"(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?\s*(?:[kmb]|cr)\b)"
)
# Linear-time operator-anchored arithmetic check (catches +, -, *, /, ×, x, compact 300x2, plus, minus, times,
# including expressions where an optional currency suffix separates the left operand from the operator, e.g. "300rs x 2").
_ARITHMETIC_AMOUNT_RE = re.compile(
    r"(?i)\d(?:\s*(?:₹|/-|(?:rs\.?|inr|rupees?|rupaye?)\b))?\s*"
    r"(?:[+*/×-]|\b(?:plus|minus|times|x)\b|(?<=\d)x(?=\d))"
    r"\s*(?:(?:₹|\brs\.?|\binr)\s*)?\d"
)

# Unified per-unit nouns shared by BOTH slash-based ("Rs 300/kg", "Rs 300 / item") and word-based
# ("Rs 300 per kilogram", "300 rupees per pack") per-unit rate detection.
_PER_UNIT_NOUNS = frozenset({
    "item", "items", "piece", "pieces", "pc", "pcs", "unit", "units",
    "product", "products", "box", "boxes", "pair", "pairs",
    "pack", "packs", "packet", "packets", "bottle", "bottles",
    "kg", "kgs", "kilogram", "kilograms", "g", "gm", "gms", "gram", "grams",
    "l", "ml", "liter", "liters", "litre", "litres",
    "dozen", "dozens", "set", "sets", "ea", "each",
})
_SLASH_PER_UNIT_RE = re.compile(
    r"(?i)(?:\d(?:\s*(?:₹|(?:rs\.?|inr|rupees?|rupaye?)\b))?"
    r"|\b(?:hundred|thousand|sau|hazaar|hazar|rupees?|rupaye?)\b)"
    r"\s*/\s*(?:" + "|".join(sorted(_PER_UNIT_NOUNS, key=len, reverse=True)) + r")\b"
)

# Unquantified additive financial scope (single-turn and multi-turn follow-up turns, e.g.
# "refund Rs 300 and include the delivery fee", "Also include the delivery fee.",
# "Plus the delivery fee.", "Include shipping too.", "The delivery charge should be included too.").
# Fails closed so an unquantified extra fee/tax/balance is never silently assumed to be zero.
_SCOPE_CHARGE_NOUNS = (
    r"(?:delivery(?:\s+(?:fee|fees|charge|charges|cost))?|shipping(?:\s+(?:fee|fees|charge|charges|cost))?"
    r"|packaging(?:\s+(?:fee|fees|charge|charges|cost))?|handling(?:\s+(?:fee|fees|charge|charges|cost))?"
    r"|tax(?:es)?|gst|fees?|charges?|surcharges?|costs?|expenses?|balance|difference|tip|interest)"
)
_ADDITIVE_UNQUANTIFIED_SCOPE_RE = re.compile(
    rf"(?i)(?:"
    rf"\b(?:and\s+(?:include|add|cover|also\s+refund|also\s+return|also\s+reimburse)"
    rf"|also\s+(?:include|add|cover|refund|return|reimburse)"
    rf"|including|plus|along\s+with|as\s+well\s+as|on\s+top\s+of)\s+"
    rf"(?:the\s+|my\s+|any\s+|all\s+)?(?:additional\s+|extra\s+|remaining\s+|other\s+)?"
    rf"{_SCOPE_CHARGE_NOUNS}\b"
    rf"|(?:^|[.!?;,\n]\s*)(?:please\s+)?(?:include|add|cover)\s+"
    rf"(?:the\s+|my\s+|any\s+|all\s+)?(?:additional\s+|extra\s+|remaining\s+|other\s+)?"
    rf"{_SCOPE_CHARGE_NOUNS}\b"
    rf"|\b{_SCOPE_CHARGE_NOUNS}\s+(?:should|must|needs?\s+to|ought\s+to)\s+be\s+(?:included|added|covered|refunded)\b"
    rf"|\b(?:and|plus)\s+(?:the\s+|my\s+|all\s+)?(?:additional\s+|extra\s+|remaining\s+)?"
    rf"(?:delivery\s+(?:fee|fees|charge|charges|cost)|shipping\s+(?:fee|fees|charge|charges|cost)"
    rf"|packaging\s+(?:fee|fees|charge|charges|cost)|handling\s+(?:fee|fees|charge|charges|cost)"
    rf"|additional\s+(?:charges?|fees?|expenses?)|extra\s+(?:charges?|fees?|expenses?)"
    rf"|remaining\s+balance|tax(?:es)?|gst|fees?|surcharges?)\b(?!\s+(?:is|was|were|came|cost)\b)"
    rf")"
)

# Monetary amount patterns (digits):
# - Comma branch requires at least one comma (`+`) so uncommad 4+-digit amounts never truncate at 3 digits.
# - Supports optional ":" / "=" separators and compact currency suffixes ("1500rs", "1500inr", "1500rupees").
# - Lookaheads allow sentence punctuation ("Rs 1500, thanks.", "1500rs,") while rejecting "1500,00" or "1500abc".
_NUM_CORE = r"(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?"
_NUM_TOKEN = rf"{_NUM_CORE}(?![\da-zA-Z])(?!,\d)(?!\.\d)"
_BARE_AMOUNT_RE = re.compile(rf"(?<![\w,])({_NUM_TOKEN})(?!\w)")
_BARE_MALFORMED_SUFFIX_RE = re.compile(
    r"(?i)(?<![\d,])\d+(?:,\d+)*(?:\.\d+)?(?!\d)(?!(?:rs|inr|rupees?|rupaye?)\b)[a-zA-Z]+\b"
)
_CURRENCY_PREFIX_RE = re.compile(rf"(?i)(?:₹|\brs\.?|\binr)\s*(?:[:=]\s*)?({_NUM_TOKEN})")
_CURRENCY_SUFFIX_RE = re.compile(
    rf"(?i)(?<![\w,])({_NUM_CORE})(?!,\d)(?!\.\d)\s*(?:₹|/-|(?:rs\.?|inr|rupees?|rupaye?)(?![a-zA-Z]))"
)
_CONTEXT_AMOUNT_RE = re.compile(
    rf"(?i)\b(?:refund|wapas|return|reimburse|amount|paisa|paise)\s*"
    rf"(?:(?:[:=]\s*)|\s+(?:of\s+|is\s+|was\s+|me\s+|for\s+|karo\s+|kar\s+do\s+|sirf\s+|only\s+)?)"
    rf"({_NUM_TOKEN})\b"
)
# Bare amount directly governing a post-positioned refund verb (e.g. "I want 300 refunded", "I want 300 back").
_POST_REFUND_AMOUNT_RE = re.compile(
    rf"(?i)(?:(?<![\w,])({_NUM_TOKEN})\s+(?:to\s+be\s+)?(?:refunded|reimbursed)\b"
    rf"|\b(?:want|need|get|give\s+me)\s+({_NUM_TOKEN})\s+back\b)"
)
# Bare descriptive monetary mentions without a currency prefix (e.g. "I paid 300", "costs 300",
# "invoice total is 500", "500 invoice") so descriptive conflicts never get ignored or default to full refund.
_DESCRIPTIVE_BARE_BEFORE_RE = re.compile(
    rf"(?i)\b(?:"
    rf"cost(?:s|ed|ing)?|worth|paid|paying|charged?"
    rf"|priced?\s+(?:at|is|was)"
    rf"|(?:invoice|bill|receipt|order|cart|mrp|label|box|tag|sticker)\s+(?:total\s+)?(?:is|was|says|shows|reads|lists|of|for)"
    rf"|(?:total|price|fee|charge|shipping|delivery\s+(?:charge|fee|cost))\s+(?:is|was|of|came\s+to)"
    rf")\s+({_NUM_TOKEN})\b"
)
_DESCRIPTIVE_BARE_AFTER_RE = re.compile(
    rf"(?i)(?<![\w,])({_NUM_TOKEN})\s+(?:invoice|bill|receipt|charge|charges|fee|fees|price|cost|mrp)\b"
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
_CORE_NUMBER_WORDS = _ALL_NUMBER_WORDS - {"and"}
_SCALE_WORDS = frozenset({"hundred", "thousand", "sau", "hazaar", "hazar"})
_UNIT_WORDS = frozenset(_EN_UNITS) | frozenset(_HI_UNITS)

_CURRENCY_SUFFIX_WORDS = frozenset({"rupee", "rupees", "rupay", "rupaye", "rs", "inr"})
_CURRENCY_PREFIX_WORDS = frozenset({"₹", "rs", "inr"})
_RUPEE_SUFFIX_WORDS = frozenset({"rupee", "rupees", "rupay", "rupaye"})
_REFUND_CUE_WORDS = frozenset({"refund", "wapas", "return", "reimburse", "amount", "paisa", "paise"})
_REFUND_FILLER_WORDS = frozenset({"of", "me", "for", "karo", "do", "sirf", "only"})
_BENIGN_CURRENCY_NEIGHBORS = frozenset({
    "my", "the", "a", "an", "full", "total", "entire", "all", "paid", "in", "for", "of",
    "refund", "return", "wapas", "vapas", "indian", "me", "give", "send", "back",
    "ka", "ke", "ki", "mera", "mere", "apne", "please", "with", "no",
})
_QUANTITY_NOUNS = frozenset({
    "mug", "mugs", "item", "items", "order", "orders", "day", "days", "week", "weeks",
    "month", "months", "hour", "hours", "piece", "pieces", "bottle", "bottles", "mat", "mats",
    "pair", "pairs", "box", "boxes", "unit", "units", "time", "times", "product", "products",
    "pack", "packs", "packet", "packets", "set", "sets", "bag", "bags", "cable", "cables",
    "shoe", "shoes", "fan", "fans", "lamp", "lamps", "speaker", "speakers", "kettle", "kettles",
    "cooker", "cookers", "bedsheet", "bedsheets", "backpack", "backpacks", "clock", "clocks",
    "tawa", "tawas", "cushion", "cushions", "notebook", "notebooks", "stand", "stands",
})
_NON_MONETARY_AFTER_NUM_RE = re.compile(
    r"(?i)^\s*(?:"
    r"(?:min\s+ago|mins?|minutes?|secs?|seconds?)\b"
    r"|(?:of\s+(?:the\s+|my\s+)?)?"
    r"(?:(?:damaged|broken|torn|cracked|defective|missing|wrong|extra|new|old|small|large)\s+)?"
    r"(?:" + "|".join(sorted(_QUANTITY_NOUNS, key=len, reverse=True)) + r")\b"
    r")"
)
_NON_MONETARY_BEFORE_NUM_RE = re.compile(
    r"(?i)(?:#|\b(?:item|order|piece|unit|line|step|option|part|pack\s+of|set\s+of|box\s+of))\s*$"
)
_VAGUE_QUALIFIERS = frozenset({
    "around", "about", "approx", "approximately", "roughly", "nearly", "almost",
    "maybe", "perhaps", "possibly", "probably", "circa", "couple", "few", "several",
    "upto", "over", "under", "above", "below", "exceeding", "between", "either",
    "minimum", "maximum", "min", "max",
})
_TWO_WORD_PREFIX_BOUNDS = frozenset({
    ("at", "least"), ("at", "most"), ("up", "to"),
    ("more", "than"), ("less", "than"), ("greater", "than"), ("fewer", "than"),
    ("not", "exceeding"), ("close", "to"),
    ("minimum", "of"), ("maximum", "of"), ("min", "of"), ("max", "of"),
    ("couple", "of"),
})
_THREE_WORD_PREFIX_BOUNDS = frozenset({
    ("no", "more", "than"), ("not", "more", "than"),
    ("no", "less", "than"), ("not", "less", "than"),
    ("as", "much", "as"), ("as", "little", "as"),
})
_TWO_WORD_POSTFIX_BOUNDS = frozenset({
    ("or", "more"), ("or", "less"), ("or", "above"), ("or", "below"),
    ("or", "over"), ("or", "under"), ("or", "higher"), ("or", "lower"), ("or", "so"),
    ("for", "each"),
    ("i", "think"), ("i", "guess"), ("if", "possible"),
}) | frozenset(("per", unit) for unit in _PER_UNIT_NOUNS)
_ONE_WORD_POSTFIX_BOUNDS = frozenset({
    "plus", "ish", "approx", "approximately", "roughly", "minimum", "maximum", "max",
    "each", "apiece", "maybe", "perhaps", "possibly", "probably",
})
_CHOICE_CONNECTOR_WORDS = frozenset({"or", "versus", "vs"})
_UNSUPPORTED_WRITTEN_TOKENS = frozenset({
    "lakh", "lakhs", "lac", "lacs", "crore", "crores", "million", "billion", "dozen",
    "sawa", "sava", "dedh", "dhai", "paune", "sadhe", "saadhe", "quarter", "third",
})

# Clause-level guards separating descriptive prose amounts (product prices, fees, invoices, historical payments)
# from explicit requested refund amounts.
_DESCRIPTIVE_BEFORE_RE = re.compile(
    r"(?i)\b(?:"
    r"cost(?:s|ed|ing)?|worth|paid|paying|pay|charged?|charges?"
    r"|fee|fees|price[ds]?|invoice(?:\s+total)?|bill(?:\s+total)?|receipt|mrp"
    r"|(?:box|label|tag|sticker|packaging|invoice|bill|receipt)\s+(?:says|shows|reads|lists|states|mentions)"
    r"|total\s+(?:is|was|came\s+to)"
    r"|shipping(?:\s+(?:cost|fee|charge))?"
    r"|delivery\s+(?:cost|fee|charge)"
    r")\b"
)
_DESCRIPTIVE_AFTER_RE = re.compile(
    r"(?i)^\s*(?:charge|charges|fee|fees|shipping|delivery|tax|gst|price|cost|bill|invoice|mrp)\b"
)
_CLAUSE_REFUND_BINDING_RE = re.compile(
    r"(?i)\b(?:"
    r"refund(?:ed|ing|s)?|money\s+back|reimburse(?:d|ment)?|return|wapas|vapas|lauta|pais[ae]|amount|back"
    r")\b"
)
_CLAUSE_CONJUNCTION_RE = re.compile(r"(?i)\b(?:and|but|because|so|while|although)\b")

# Linear-time flat tokenizer for written-number & range/bound scanning (no nested quantifiers, O(n) worst-case).
_FLAT_TOKEN_RE = re.compile(r"[a-zA-Z]+|\d+(?:\.\d+)?|/-|₹|[.,-]")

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
    r"courier(?!\s+(?:fee|fees|charge|charges|cost|costs|expense|expenses)\b)|shipped|out\s+for\s+delivery"
    r"|hasn'?t\s+arrived|haven'?t\s+received|not\s+(?:yet\s+)?(?:arrived|delivered|received)"
    r"|abhi\s+tak\s+nahi\s+(?:aaya|aya|mila)"
    r")\b"
)

# Ambiguous double negatives or contradictory cancellation + confirmation phrases -> escalate.
_AMBIGUOUS_NEGATION_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:don'?t|do\s+not)\s+not\b"
    r"|(?:don'?t|do\s+not)\s+(?:cancel|stop|withdraw)\s+(?:my\s+|the\s+)?refund\b"
    r"|not\s+that\s+i\s+don'?t\s+want\s+(?:a\s+)?refund\b"
    r")\b"
)

_POSITIVE_REAFFIRM_RE = re.compile(
    r"(?i)\b(?:please\s+refund|go\s+ahead|confirm\s+(?:the\s+|my\s+)?refund|actually\s+(?:do\s+)?refund|i\s+do\s+want\s+(?:a\s+|the\s+)?refund)\b"
)

# Word-anchored withdrawal clauses used for both withdrawal detection and single-turn self-contradictions.
_TRAILING_WITHDRAWAL_RE = re.compile(
    r"(?i)\b(?:"
    r"actually\s+no|wait\s*,?\s*no|no\s*,?\s*wait|nope|nah|no\s*,\s*stop"
    r"|(?:actually\s+)?wait\s*,?\s*(?:stop|hold\s+on)"
    r"|(?:nahi|nahin)\s*,\s*(?:mat\s+karo|rehne\s+do|chhodo|chodo)"
    r")\b"
)
# Bounded tail-only check for standalone or clause-final "no" / "stop" / "nahi" (evaluated only on the last <=32 chars).
_STANDALONE_NO_STOP_RE = re.compile(r"(?i)^\s*(?:no|stop|nahi|nahin)\s*[.!?]?\s*$")
_CLAUSE_FINAL_NO_STOP_RE = re.compile(r"(?i)[.!?;—–-]\s*(?:no|stop|nahi|nahin)\s*[.!?]?\s*$")

# Comprehensive refund negation, cancellation, and withdrawal patterns (English + Hinglish).
# All alternatives are word-anchored and govern refund verbs/objects so benign negations
# (e.g. "item is not working, please refund") are never falsely rejected.
_REFUND_NEGATION_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:do\s+not|don'?t)\s+(?:refund|do\s+it|proceed|process|issue|give|send|submit)"
    r"|(?:do\s+not|don'?t)\s+(?:want|need)\s+(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)"
    r"|(?:do\s+not|don'?t)\s+(?:think|believe|feel|expect|suppose|imagine)\s+"
    r"(?:(?:that\s+)?(?:i|we)\s+(?:want|need|should|will|'ll)\s+(?:(?:to\s+)?refund\b|(?:(?:to\s+)?(?:request|ask\s+for|get|submit|file|claim)\s+)?(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)\b)"
    r"|(?:that\s+)?(?:a\s+|the\s+|my\s+)?(?:refund|money\s+back)\s+(?:is|would\s+be)\s+(?:necessary|needed|required|worth\s+it|right|appropriate)\b)"
    r"|(?:do\s+not|don'?t|will\s+not|won'?t|would\s+not|wouldn'?t)\s+(?:want|need|wish|plan|intend)\s+to\s+(?:refund\b|(?:request|ask\s+for|get|submit|file|claim|pursue|process)\s+(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)\b)"
    r"|(?:will\s+not|won'?t|would\s+not|wouldn'?t)\s+be\s+(?:asking(?:\s+for)?|requesting|submitting|filing(?:\s+for)?|claiming|pursuing|getting|refunding|proceeding\s+with)\b"
    r"|(?:will\s+not|won'?t|would\s+not|wouldn'?t|do\s+not|don'?t)\s+(?:ask\s+for|request|submit|file|claim|pursue)\s+(?:(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)|one|it)\b"
    r"|(?:am|'?m|are|'?re)\s+not\s+going\s+to\s+(?:refund\b|(?:request|ask\s+for|get|submit|file|claim|pursue|proceed\s+with)\s+(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)\b)"
    r"|(?:am|'?m|are|'?re)\s+no\s+longer\s+(?:asking\s+for|requesting|seeking|wanting|needing|pursuing|proceeding\s+with)\s+(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)\b"
    r"|(?:decided|chose|chosen|prefer(?:red)?|opted|plan(?:ned|ning)?|going)\s+not\s+to\s+(?:refund\b|(?:request|ask\s+for|get|submit|file|claim|pursue|process)\s+(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)\b)"
    r"|(?:decided|chose|chosen|opted|voted|resolved)\s+against\s+(?:refund(?:ing)?\b|(?:request(?:ing)?|ask(?:ing)?\s+for|get(?:ting)?|submit(?:ting)?|fil(?:e|ing)|claim(?:ing)?|pursu(?:e|ing)|process(?:ing)?)\s+(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)\b|(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)\b)"
    r"|(?:was\s+(?:going\s+to|planning\s+to|about\s+to|considering)|planned\s+to|thought\s+about)\b[^.!?\n]{0,60}\bbut\s+(?:i\s+)?(?:won'?t|will\s+not|don'?t|do\s+not|am\s+not|'?m\s+not|shan'?t|decided\s+not\s+to|decided\s+against)\b"
    r"|rather\s+not\s+(?:refund\b|(?:request|ask\s+for|get|submit|file|claim|pursue|process)\s+(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)\b)"
    r"|(?:am|'?m|are|'?re)\s+not\s+(?:asking\s+for|requesting|seeking|claiming|filing\s+for|wanting)\s+(?:a\s+|the\s+|my\s+|any\s+)?(?:refund|money\s+back)\b"
    r"|no\s+refund"
    r"|cancel\s+(?:my\s+|the\s+)?refund(?:\s+request)?"
    r"|withdraw\s+(?:my\s+|the\s+)?refund(?:\s+request)?"
    r"|stop\s+(?:my\s+|the\s+)?refund"
    r"|forget\s+(?:about\s+)?(?:the\s+|my\s+)?refund"
    r"|no\s+longer\s+(?:need|want)\s+(?:to\s+(?:request|ask\s+for|get|submit|file|claim|refund)\b|(?:a\s+|the\s+|my\s+)?(?:refund|money\s+back)\b)"
    r"|not\s+(?:a\s+|the\s+)?refund"
    r"|instead\s+of\s+(?:a\s+)?refund"
    r"|hold\s+off(?:\s+on)?(?:\s+(?:the\s+|my\s+)?refund(?:ing)?)?"
    r"|hold\s+on"
    r"|changed\s+my\s+mind"
    r"|skip\s+it|drop\s+it|leave\s+it|forget\s+it"
    r"|never\s*mind"
    r"|not\s+(?:right\s+)?now|not\s+yet|maybe\s+later|let\s+me\s+(?:think|check)"
    r"|actually\s+no|wait\s*,?\s*no|no\s*,?\s*wait|nope|nah|no\s*,\s*stop"
    r"|(?:actually\s+)?wait\s*,?\s*(?:stop|hold\s+on)"
    r"|please\s+stop|stop\s+it"
    r"|refund\s+(?:mat\s+kar(?:o|na|naa|iye|do)|nahi\s+chahiye|cancel\s+karo)"
    r"|pais[ae]\s+wapas\s+nahi\s+chahiye"
    r"|mat\s+kar(?:o|na|naa|iye)|nahi\s+chahiye|rehne\s+do|chhodo|chodo|ruk\s+jao"
    r"|abhi\s+nahi(?!\s+(?:aaya|aya|mila|pahuncha|pahunche|deliver))"
    r")\b"
)

# Clause-ordered prior reversal followed by a clean new sentence/pivot (e.g.
# "I changed my mind. Please refund BL-10001.", "I previously cancelled, but now please refund BL-10001.",
# "I no longer want to cancel the refund. Please proceed with it.").
_PRIOR_REVERSAL_PREFIX_RE = re.compile(
    r"(?i)^\s*(?:(?:for\s+|regarding\s+|on\s+|order\s+)?BL[-\s]?\d{4,6}\s*[:,—–-]?\s*)?"
    r"(?P<rev>(?:i(?:'ve|\s+have)?\s+)?changed\s+my\s+mind"
    r"|i\s+(?:previously|earlier)\s+(?:cancelled|canceled|withdrew(?:\s+(?:my|the)\s+refund)?)"
    r"|i\s+no\s+longer\s+(?:want|need)\s+to\s+cancel(?:\s+(?:my|the)\s+refund)?)"
    r"\s*(?:[.!;]+|,\s*but\s+now\b|\s+but\s+now\b)\s*(?P<tail>.+)$"
)
_PROCEED_WITH_REFUND_TAIL_RE = re.compile(
    r"(?i)\b(?:please\s+)?proceed\s+with\s+(?:it|the\s+refund|my\s+refund|a\s+refund)\b"
)

_REPLACEMENT_RE = re.compile(r"(?i)\b(?:replacement|replace\s+(?:it|this|the\s+item|my\s+order)|exchange)\b")

# Broad refund-topic detector (identifies that refund/return was mentioned at all — NOT sufficient by itself
# to authorize a refund; active authorization requires `_ACTIONABLE_REFUND_CMD_RE`).
_REFUND_RE = re.compile(
    r"(?i)\b(?:"
    r"refund(?:ed|ing|s)?|money\s+back|reimburse(?:d|ment)?"
    r"|return\s+(?:it|this|the|my(?:\s+money)?|order|money|karna|kar\s+do|karo|please)"
    r"|pais[ae]\s+(?:wapas|vapas|lauta|return|back)"
    r"|wapas\s+(?:karo|kar\s+do|chahiye|bhejna|de\s+do)"
    r"|vapas\s+(?:karo|kar\s+do|chahiye)"
    r")\b"
)

# Positive actionable refund-command grammar: establishes a current, explicit customer command to refund
# (English + Hinglish), so bare occurrences of "refund" in questions, stories, or non-actionable prose
# never default to ACTIVE_REFUND_COMMAND.
_ACTIONABLE_REFUND_CMD_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:please|kindly|now|just|go\s+ahead\s+and)\s+"
    r"(?:(?:process|issue|initiate|do)\s+(?:a\s+|the\s+|my\s+)?)?(?:refund|reimburse)\b"
    r"|(?:^|[.!?;,\n—–]\s*|\b(?:so|and|but|then)\s+)(?:please\s+|kindly\s+|now\s+)?(?:refund|reimburse)\b"
    r"|\b(?:refund|reimburse)\s+(?:please|plz|it|this|me|my|the|order|BL[-\s]?\d{4,6}|Rs\.?|INR|₹"
    r"|all|everything|half|aadha|quarter|partial|full|entire|some|about|around|approx|at\s+least|at\s+most"
    r"|up\s+to|more\s+than|less\s+than|over|under|between|either|no\s+more|not\s+more|minus|negative|nan|inf|infinity"
    r"|karo|kar\s+do|chahiye|de\s+do|[:=]|[-+~(<≤≥±\d]"
    r"|(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
    r"|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
    r"|ek|do|teen|chaar|char|paanch|panch|chhe|che|saat|aath|nau|das|bees|bis|tees|tis|chalis|chaalis"
    r"|pachaas|pachas|saath|sattar|assi|nabbe|pachees|pachis|pachattar|sawa|sava|dedh|dhai|paune|sadhe|saadhe|saterah)\b)"
    r"|\b(?:refund|reimburse)\s*[.!]*\s*$"
    r"|\b(?:rs\.?|inr|₹|rupees?|rupaye?|\d)\s+refund(?:\s+(?:please|karo|kar\s+do|chahiye))?\b"
    r"|\b(?:i|we)\s+(?:definitely\s+|really\s+|now\s+)?(?:want|need|would\s+like|'?d\s+like|am\s+requesting|'?m\s+requesting|am\s+asking\s+for|'?m\s+asking\s+for|request|require)\s+"
    r"(?:(?:to\s+)?(?:get|have|request|submit|file|receive|claim)\s+)?(?:a\s+|the\s+|my\s+|this\s+|an\s+)?(?:full\s+|entire\s+|partial\s+|complete\s+|new\s+)?(?:refund|reimbursement|money\s+back)\b"
    r"|\b(?:i|we)\s+(?:definitely\s+|really\s+|now\s+)?(?:want|need|would\s+like|'?d\s+like)\s+[^\n!?;]{1,50}?\b(?:refunded|reimbursed)\b"
    r"|\b(?:should|needs?\s+to|must|has\s+to|to)\s+be\s+(?:refunded|reimbursed)\b"
    r"|\b(?:process|issue|initiate|start|submit|open|create|file|make|raise|begin|give\s+me|send\s+me|provide)\s+"
    r"(?:a\s+|the\s+|my\s+)?(?:full\s+|entire\s+|partial\s+|complete\s+|new\s+)?(?:refund|reimbursement|money\s+back)\b"
    r"|\b(?:i|we)\s+(?:have\s+)?decided\s+to\s+(?:request\s+(?:a\s+|the\s+|my\s+)?refund|get\s+(?:a\s+|the\s+|my\s+)?refund|refund|do\s+it)\b"
    r"|\b(?:i|we)\s+(?:want|need)\s+one\s+now\b"
    r"|\b(?:return\s+(?:it|this|the|my(?:\s+money)?|order|money|karna|kar\s+do|karo|please)"
    r"|money\s+back\b"
    r"|pais[ae]\s+(?:wapas|vapas|lauta|return|back)"
    r"|wapas\s+(?:karo|kar\s+do|chahiye|bhejna|de\s+do)"
    r"|vapas\s+(?:karo|kar\s+do|chahiye))\b"
    r")"
)

# Uncertain, tentative, or conditional customer language that must NEVER trigger automatic refund execution.
# Supports intervening adverbs ("still considering", "currently considering", "only considering") and
# deliberation clauses ("considering whether to request", "not ready to request", "weighing whether").
_TENTATIVE_INTENT_RE = re.compile(
    r"(?i)\b(?:"
    r"still\s+deciding"
    r"|(?:haven'?t|have\s+not|not\s+yet)\s+decided"
    r"|(?:i'?m|i\s+am)\s+(?:(?:still|currently|only|just|merely)\s+)?"
    r"(?:considering|thinking\s+(?:about|of)|weighing|deciding|unsure|not\s+sure|undecided|debating|wondering"
    r"|not\s+ready\s+to\s+(?:request|ask\s+for|get|submit|file|refund))"
    r"|(?:(?:still|currently|only|just|merely)\s+)?(?:considering|thinking\s+(?:about|of)|weighing)\s+"
    r"(?:whether|if|about|requesting|asking|getting|(?:a\s+|the\s+|my\s+)?refund)"
    r"|not\s+ready\s+to\s+(?:request|ask\s+for|get|submit|file|refund)"
    r"|undecided\s+(?:about|on|whether)"
    r"|not\s+sure\s+(?:if|whether|about|i\b|we\b|that\b)"
    r"|(?:might|may)\s+(?:not\s+)?(?:consider|ask|request|want|need|refund|return|get)"
    r"|maybe|perhaps|possibly|probably"
    r"|i\s+think|i\s+guess|if\s+possible"
    r")\b"
)
_PAST_HESITATION_CONTRAST_RE = re.compile(
    r"(?i)\b(?:was\s+(?:considering|thinking(?:\s+(?:about|of))?|unsure|not\s+sure|undecided|still\s+deciding)|wasn'?t\s+sure|previously\s+(?:said|thought|considered))\b"
    r"[^.!?\n]*\b(?:but\s+now|now\s+please|now\s+i\s+want)\b"
)

# Non-actionable refund mentions: informational/policy/timing/eligibility/process questions, hypothetical
# conditionals, permission queries ("can I get a refund"), and historical past-tense refund references.
# These must NEVER trigger refund execution; they route safely to handoff.
_NON_ACTIONABLE_REFUND_QUESTION_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:how\s+(?:long|many\s+days|much\s+time)|when\s+(?:will|does|do))\b[^.!?\n]{0,55}\b(?:refunds?|money\s+back)\b"
    r"|(?:how\s+(?:do|does)|explain\s+how|tell\s+me\s+how)\s+(?:a\s+|the\s+|your\s+)?refunds?(?:\s+process)?\s+work\b"
    r"|(?:can|could)\s+you\s+(?:explain|tell\s+me|clarify)\b[^.!?\n]{0,55}\brefunds?\b"
    r"|(?:what\s+(?:is|are)|tell\s+me(?:\s+about)?|explain)\s+(?:your\s+|the\s+)?refund\s+(?:policy|rules?|process|window|terms|timeline|status)\b"
    r"|(?:status\s+of\s+(?:my\s+|the\s+)?refund|refund\s+status|what\s+happened\s+to\s+(?:my\s+|the\s+)?refund)\b"
    r"|(?:is|are|am\s+i|would|could|can|will|does|do)\b[^.!?\n]{0,40}\b(?:eligible|qualif(?:y|ies)|covered|entitled)\s+for\s+(?:a\s+)?refund\b"
    r"|does\b[^.!?\n]{0,30}\b(?:qualify|count|allow)\s+for\s+(?:a\s+)?refund\b"
    r"|what\s+(?:happens|would\s+happen)\s+(?:if|when|after|once|before|next)\b"
    r"|what\s+if\s+(?:i|we|it)\b"
    r"|(?:suppose|assuming|hypothetically)\b"
    r"|(?:can|could|would|will)\s+i\s+(?:get|receive|request|ask\s+for|claim|have)\s+(?:a\s+)?refund\b"
    r"|(?:do|does)\s+(?:you|basket\s+lane|the\s+store)\s+(?:offer|give|allow|provide|do)\s+refunds?\b"
    r"|if\b[^.!?\n]{0,50}\b(?:breaks?|broke|stops?\s+working|stopped\s+working|fails?|failed|arrives?\s+(?:damaged|broken|torn|defective)|arrived\s+(?:damaged|broken|torn|defective)|(?:is|was|were|gets?|becomes?)\s+(?:damaged|broken|torn|defective)|doesn'?t\s+work|does\s+not\s+work|didn'?t\s+work|request\s+a\s+refund|ask\s+for\s+a\s+refund|return\s+(?:it|this|the|my|BL[-\s]?\d{4,6}))\b"
    r")\b"
)
_HISTORICAL_REFUND_MENTION_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:i|we)\s+(?:got|received|had|requested|submitted|filed(?:\s+for)?|asked\s+for|applied\s+for)\s+(?:a\s+|the\s+|my\s+)?refund(?:\s+request)?\b"
    r"|(?:last\s+(?:week|month|year)|yesterday|previously|earlier|in\s+the\s+past|\d+\s+days?\s+ago)\b[^.!?\n]{0,40}\b(?:got|received|had|was\s+given|requested|submitted)\s+(?:a\s+)?refund\b"
    r"|was\s+refunded\b"
    r")"
)
_ACTIVE_CURRENT_REFUND_CMD_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:please\s+|now\s+)(?:refund|reimburse|return)\b"
    r"|(?:i|we)\s+(?:want|need|would\s+like)\s+(?:a\s+|the\s+|my\s+)?refund\b"
    r"|refund\s+(?:BL[-\s]?\d{4,6}|my\s+order|this\s+order|it|Rs\.?|INR|₹|\d)"
    r")\b"
)

# Structural assistant-text sanitization: removes HTML citation/code elements, fenced code blocks,
# inline Markdown code, Markdown blockquotes, quoted spans, and explicit example/documentation clauses
# so FAQ/documentation citations never falsely trigger dialog-state transitions (while preserving genuine questions).
_HTML_CITATION_TAG_RE = re.compile(r"(?i)<(/?)(blockquote|q|code|pre)\b[^>]*>")
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_BLOCKQUOTE_LINE_RE = re.compile(r"(?m)^[ \t]*>.*$")
_QUOTED_TEXT_RE = re.compile(r'(?i)"[^"]*"|\u201c[^\u201d]*\u201d|(?<!\w)\'[^\']{2,}\'(?!\w)|&quot;(?:(?!&quot;).)*&quot;')
_EXAMPLE_CLAUSE_RE = re.compile(
    r"(?i)(?:\b(?:for\s+example|for\s+instance|e\.g\.|example)(?:\s*[:,]\s*|\s+)"
    r"[^.!?\n]*(?:[.!?](?:\s+(?:is|are|was|were|only|applies|appears|means|shows|explains|indicates)\b[^.!?\n]*[.!?]?)?)?"
    r"|\b(?:our\s+)?(?:documentation|docs|faq|guide|manual|help\s+article|prompt\s+template)\s+"
    r"(?:asks|says|mentions|states|shows|includes|notes|uses|explains|describes|lists)\b[^.,;!?\n]*[.!?]?)"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?i)(?:[.!?;\n]+|,\s*(?=(?:if|however|but|unfortunately|so|although|though)\b))")

# Hypothetical, conditional, or policy-explaining framing inside an assistant sentence.
# Sentences matching this describe what *would* or *might* happen rather than an actual denial outcome.
_HYPOTHETICAL_SENTENCE_RE = re.compile(
    r"(?i)\b(?:"
    r"if\b"
    r"|should\s+(?:your|the|a|this)\b"
    r"|in\s+case\b|in\s+the\s+event\b|suppose\b|assuming\b"
    r"|what\s+happens\s+(?:when|if)\b"
    r"|when\s+a\s+refund\b"
    r"|(?:may|might|could|can|would|will\s+likely)\s+be\s+(?:not\s+approved|denied|rejected|declined|refused)"
    r")"
)

# Structural clause-level grammatical mood detectors for questions, advice, past-action inquiries,
# and conditionals so interrogative/conditional refund mentions fail closed without endless blocklists.
_DISCOURSE_PREFIX_RE = re.compile(
    r"(?i)^(?:"
    r"(?:hi|hello|hey|well|so|um|uh|wait|actually|sorry|excuse\s+me|please|kindly|btw|by\s+the\s+way"
    r"|just\s+checking|quick\s+question|one\s+question|question)\s*[:,—–-]?\s*"
    r"|(?:for|about|regarding|on)\s+(?:order\s+)?BL[-\s]?\d{4,6}\s*[:,—–-]?\s*"
    r")+"
)
_INTERROGATIVE_CLAUSE_START_RE = re.compile(
    r"(?i)^(?:"
    r"(?:what|why|how|when|where|which|who|whom|whose|whether)\b"
    r"|(?:(?:did|do|does|have|has|had|is|are|was|were|am|will|would|shall|should|can|could|may|might)(?:n'?t)?)"
    r"\s+(?:i|we|you|they|he|she|it|this|that|there|my|the|your|our|a|an|any|some|order|BL[-\s]?\d{4,6}|not)\b"
    r")"
)
_CONDITIONAL_CLAUSE_RE = re.compile(
    r"(?i)\b(?:if|unless|whether|in\s+case|provided\s+that|assuming|suppose|hypothetically)\b"
)
_GENERAL_INQUIRY_PHRASE_RE = re.compile(
    r"(?i)\b(?:have\s+a\s+question|quick\s+question|question\s+about|wondering\s+(?:about|if|whether)|what\s+about)\b"
)
# Historical/past-action framing on a standalone non-command sentence (excludes present self-correction "I meant").
_HISTORICAL_ACTION_SENTENCE_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:yesterday|last\s+(?:week|month|year)|previously|earlier|in\s+the\s+past|\d+\s+days?\s+ago)\b"
    r"[^.!?\n]{0,40}\b(?:asked|requested|wanted|got|received|had|said|wrote|mentioned|submitted|applied)\b"
    r"|(?:i|we)\s+(?:previously|earlier)\s+(?:asked|requested|wanted|got|received|had|said|wrote|mentioned|submitted|applied)\b"
    r"|(?:i|we)\s+(?:got|received|had|asked\s+for|requested|submitted|wrote|mentioned)\s+(?:a\s+|the\s+|my\s+)?(?:full\s+|entire\s+|total\s+)?(?:refund|amount)\b"
    r")"
)
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?\n]+")

# Assistant prompt for a missing order ID (sanitized via _strip_non_assertive_assistant_spans).
_ASSISTANT_ORDER_ID_PROMPT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:what|which)\s+(?:is\s+)?(?:your\s+|the\s+)?order\s*(?:id|number|#)\b"
    r"|\b(?:share|provide|give|tell\s+me|send|enter|confirm|let\s+me\s+know|need)\b[^.!?\n]{0,30}\b(?:your\s+|the\s+)?order\s*(?:id|number|#)\b"
    r"|\bwhich\s+order\b[^.!?\n]{0,30}\b(?:refund|referring|talking|mean|this\s+is\s+for)\b"
    r")"
)
# Direct user answer supplying a single order ID (rejects questions and unrelated ownership statements).
_DIRECT_ORDER_ID_ANSWER_RE = re.compile(
    r"(?i)^\s*(?:(?:yes|yeah|sure|ok|okay|hi|hello|here(?:'s|\s+is)|it(?:'s|\s+is)|that(?:'s|\s+is)"
    r"|my\s+order(?:\s+(?:id|number))?\s+is|the\s+order(?:\s+(?:id|number))?\s+is"
    r"|order(?:\s+(?:id|number))?\s*(?:is|:)?)\s*[,:-]?\s*)*"
    r"#?BL[-\s]?\d{4,6}"
    r"(?:\s*[,!]?\s*(?:please|plz|thanks?|thank\s+you))*\s*[.!]?\s*$"
)
# Assistant prompt explicitly asking to confirm proceeding with the pending refund
# (sanitized via _strip_non_assertive_assistant_spans; excludes shipping/loyalty/other-order offers).
_ASSISTANT_REFUND_CONFIRM_PROMPT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:should|shall|may|can|would\s+you\s+like\s+me\s+to|do\s+you\s+want\s+me\s+to)"
    r"\s+(?:i\s+)?(?:proceed|go\s+ahead|continue|submit|process|issue)"
    r"(?:\s+(?:with\s+)?(?:the\s+|your\s+|this\s+)?(?:refund(?:\s+request)?|request|it|that)(?:\s+for\s+BL[-\s]?\d{4,6})?)?\s*\?"
    r"|\bjust\s+confirming\b[^.!?\n]{0,45}\b(?:refund|proceed|submit)\b"
    r"|\bplease\s+confirm\b[^.!?\n]{0,45}\b(?:refund|proceed|submit)\b"
    r")"
)
_ASSISTANT_UNRELATED_OFFER_TOPIC_RE = re.compile(
    r"(?i)\b(?:shipping\s+policy|loyalty|newsletter|club|promotions?|marketing|catalog|details\s+on)\b"
)
# Neutral initial assistant acknowledgment before a first order-ID clarification prompt
# (e.g. "I'll help you with that.", "Sure!", "Of course.", "Happy to help.", "One moment please.").
# Must never match unrelated off-topic statements, questions, order mentions, or denials.
_ASSISTANT_NEUTRAL_ACK_RE = re.compile(
    r"(?i)^\s*(?:"
    r"(?:sure|of\s+course|certainly|absolutely|understood|got\s+it|no\s+problem|no\s+worries"
    r"|happy\s+to\s+help|glad\s+to\s+help|i(?:'d|\s+would)\s+be\s+(?:happy|glad)\s+to\s+help(?:\s+(?:you\s+)?with\s+(?:that|this|your\s+request))?"
    r"|one\s+moment(?:\s+please)?|just\s+a\s+(?:moment|second|sec)(?:\s+please)?|please\s+wait(?:\s+a\s+moment)?"
    r"|thanks?\s+for\s+(?:reaching\s+out|contacting\s+us|contacting\s+basket\s+lane|letting\s+us\s+know|sharing\s+that)"
    r"|thank\s+you\s+for\s+(?:reaching\s+out|contacting\s+us|contacting\s+basket\s+lane|letting\s+us\s+know|sharing\s+that)"
    r"|(?:i(?:'ll|\s+will|\s+can)|let\s+me)\s+(?:help(?:\s+you)?\s+(?:with\s+(?:that|this|your\s+refund|your\s+request)|check\s+(?:that|this|on\s+that|into\s+that))|check\s+(?:that|this|on\s+that|into\s+that)(?:\s+for\s+you)?|look\s+into\s+(?:that|this)(?:\s+for\s+you)?)"
    r"|i\s+understand)"
    r"(?:\s*[,!.]\s*|\s+and\s+)?){1,3}[.!]?\s*$"
)

# Explicit action-oriented confirmation of a pending refund (requires an action verb such as
# proceed/continue/go ahead/confirm/submit/do it; rejects bare "Yes." and questions).
_EXPLICIT_CONFIRMATION_RE = re.compile(
    r"(?i)^\s*(?:"
    r"(?:yes|yeah|yep|yup|haan|han|ji|sure|ok|okay|alright|all\s+right|please|plz)\s*[,!]?\s*"
    r"(?:(?:please|plz)\s+)?(?:proceed|continue|go\s+ahead|confirm|confirmed|submit|do\s+it|kar\s+do|karo|process(?:\s+it)?)"
    r"(?:\s+(?:with\s+)?(?:it|this|the\s+refund|my\s+refund|order\s+BL[-\s]?\d{4,6}|BL[-\s]?\d{4,6}))?"
    r"|(?:proceed|continue|go\s+ahead|confirm|confirmed|submit\s+it|do\s+it)"
    r"(?:\s+(?:with\s+)?(?:it|this|the\s+refund|my\s+refund|order\s+BL[-\s]?\d{4,6}|BL[-\s]?\d{4,6}))?"
    r"(?:\s*[,!]?\s*(?:please|plz|thanks?|thank\s+you))?"
    r")\s*[.!]?\s*$"
)
# Bare affirmative reply without an explicit action verb ("Yes.", "Yeah", "Sure.", "Okay.", "Alright.", "Fine.", "Haan.").
# Valid ONLY when immediately answering a bound assistant refund-confirmation prompt for the same order.
_BARE_AFFIRMATIVE_RE = re.compile(
    r"(?i)^\s*(?:yes|yeah|yep|yup|sure|ok|okay|alright|all\s+right|fine|haan|han|ji)(?:\s*[,!]?\s*(?:please|plz))?\s*[.!]?\s*$"
)

# Dialog-state helpers (assistant prompts & denials never authorize actions; used strictly for dialog state).
_ASSISTANT_AMOUNT_PROMPT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:what|which)\s+(?:exact\s+)?(?:refund\s+)?amount\b"
    r"|\bhow\s+much\b[^.!?\n]{0,40}\b(?:refund(?:ed)?|wapas|return|back|like|want)\b"
    r"|\b(?:specify|enter|provide|share|tell\s+me|let\s+me\s+know|confirm)\b[^.!?\n]{0,30}\b(?:exact\s+|refund\s+)?amount\b"
    r"|\bamount\s+(?:would\s+you\s+like|you(?:'d|\s+would)\s+like|do\s+you\s+want|you\s+want|to\s+(?:be\s+)?refund)\b"
    r")"
)
_ASSISTANT_REFUND_DENIED_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:was|is|has\s+been|could\s+not\s+be|couldn'?t\s+be|cannot\s+be|can'?t\s+be)\s+"
    r"(?:not\s+approved|denied|rejected|declined|refused|ineligible|not\s+eligible)"
    r"|(?:could\s+not|couldn'?t|cannot|can'?t|will\s+not|won'?t)\s+be\s+(?:approved|issued|processed|granted)"
    r"|no\s+refund\s+(?:has\s+been|will\s+be|can\s+be)\s+(?:issued|processed|approved|granted)"
    r"|(?:(?:your|this|the)\s+)?refund(?:\s+request)?\s+(?:for\s+BL[-\s]?\d{4,6}\s+)?"
    r"(?:(?:was|is|has\s+been|could\s+not\s+be|couldn'?t\s+be|cannot\s+be|can'?t\s+be)\s+)?"
    r"(?:not\s+approved|denied|rejected|declined|refused|not\s+eligible|ineligible)"
    r"|(?:the|your|this)\s+request\s+(?:was|is|has\s+been)\s+"
    r"(?:not\s+approved|denied|rejected|declined|refused)"
    r"|(?:not\s+eligible|ineligible)\s+for\s+(?:a\s+|an\s+|this\s+|the\s+|automatic\s+)?refund"
    r"|(?:manager|reviewer|approver|team)\s+(?:has\s+)?(?:denied|rejected|declined|refused|did\s+not\s+approve|didn'?t\s+approve)"
    r"|(?:we|i)\s+(?:have\s+)?(?:denied|rejected|declined|refused)\s+(?:your|this|the)\s+(?:refund(?:\s+request)?|request)"
    r"|(?:we\s+|i\s+)?(?:cannot|can'?t|could\s+not|couldn'?t|(?:am|are)\s+unable\s+to)\s+"
    r"(?:approve|issue|process|grant|complete)\s+(?:a\s+|this\s+|your\s+|the\s+)?refund(?:\s+request)?"
    r")\b"
)
# Explicit negated-denial guard (e.g. "your refund was not declined", "is not ineligible").
_NEGATED_DENIAL_RE = re.compile(
    r"(?i)\b(?:was|is|has\s+been)\s+not\s+(?:denied|rejected|declined|refused|ineligible)\b"
)
_EXPLICIT_NEW_REFUND_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:start|submit|open|create|file|make|raise|begin)\s+(?:a\s+)?new\s+refund(?:\s+request)?"
    r"|new\s+refund\s+request"
    r")\b"
)
_ACKNOWLEDGMENT_RE = re.compile(
    r"(?i)^\s*(?:"
    r"(?:ok|okay|alright|all\s+right|sure|fine|understood|got\s+it|i\s+understand|makes\s+sense|fair\s+enough"
    r"|no\s+worries|no\s+problem|theek\s+hai|thik\s+hai|samajh\s+gaya|samajh\s+gayi)"
    r"(?:\s*[,!.]?\s*(?:thanks?|thank\s+you|thx|ty|dhanyawad|shukriya))?"
    r"|(?:thanks?|thank\s+you|thx|ty|dhanyawad|shukriya)(?:\s+(?:so\s+much|a\s+lot|anyway))?"
    r")\s*[.!?]*\s*$"
)
_AMOUNT_CORRECTION_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:make|change|update|adjust|set)\s+(?:it|that|the\s+amount|this)\s+(?:to\s+)?"
    r"|i\s+meant\s+(?:to\s+(?:say|ask\s+for)\s+)?"
    r"|instead\s+of\s+(?:(?:₹|rs\.?|inr)\s*)?\d"
    r")"
)
_ANSWER_LEADIN_RE = re.compile(
    r"(?i)^\s*(?:(?:sorry|actually|um|uh|well|okay|ok|yes|yeah|yep|sure|haan|han|ji|please|plz)\s*[,!]?\s*)*"
    r"(?:(?:it(?:'s|\s+is)|that(?:'s|\s+is)|the\s+amount\s+is)\s+"
    r"|(?:make|set|change|update)\s+(?:it|that|the\s+amount)\s+(?:to\s+)?"
    r"|i(?:'d\s+like|\s+(?:want|would\s+like|meant|need))\s+(?:a\s+refund\s+of\s+|to\s+refund\s+)?"
    r"|(?:just|only|sirf|give\s+me|refund(?:\s+of)?|amount(?:\s*[:=])?)\s+)*"
)
_ANSWER_TRAIL_RE = re.compile(
    r"(?i)(?:\s*[,!]?\s*(?:please|plz|only|sirf|thanks?|thank\s+you|instead|back|wapas|karo|kar\s+do|for\s+BL[-\s]?\d{4,6}))+\s*[.!?]*\s*$"
)
_DIRECT_ANSWER_ALLOWED_WORDS = (
    _ALL_NUMBER_WORDS
    | _CURRENCY_SUFFIX_WORDS
    | _VAGUE_QUALIFIERS
    | _UNSUPPORTED_WRITTEN_TOKENS
    | _PER_UNIT_NOUNS
    | frozenset({
        "minus", "negative", "plus", "times", "x", "point", "percent", "pct",
        "half", "aadha", "partial", "full", "entire", "total", "all", "of", "it",
        "amount", "refund", "or", "versus", "vs", "nan", "inf", "infinity",
        "at", "least", "most", "up", "to", "more", "less", "than", "greater", "fewer",
        "higher", "lower", "close", "so", "no", "not", "as", "much", "little", "ish",
        "each", "apiece", "per", "for",
        "i", "think", "guess", "if", "possible",
        "usd", "eur", "gbp", "aud", "cad", "jpy", "aed", "sgd", "chf", "cny",
        "pkr", "bdt", "npr", "nzd", "hkd", "usdt", "usdc", "btc", "eth",
        "dollar", "dollars", "euro", "euros", "pound", "pounds", "cent", "cents",
        "dirham", "dirhams", "yen", "franc", "francs", "yuan",
        "k", "m", "b", "l", "cr",
    })
)
_STANDALONE_WORD_RE = re.compile(r"(?<![0-9])[a-zA-Z]+(?![0-9])")

_REASON_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\b(?:broken|damaged|defective|torn|cracked|leaking|not\s+working|toota|tuta|kharab|kharaab|fata\s+hua)\b"),
     "Item arrived damaged or defective"),
    (re.compile(r"(?i)\b(?:wrong\s+item|galat\s+(?:item|saman|product))\b"),
     "Wrong item received"),
    (re.compile(r"(?i)\b(?:missing\s+item|incomplete)\b"),
     "Missing item in order"),
)


class RefundIntentState(str, Enum):
    """Structured refund-intent classification separating actionable commands from generic mentions."""

    NONE = "none"
    ACTIVE_REFUND_COMMAND = "active_refund_command"
    NEGATED_OR_WITHDRAWN = "negated_or_withdrawn"
    TENTATIVE_OR_UNDECIDED = "tentative_or_undecided"
    INFORMATIONAL_OR_HYPOTHETICAL = "informational_or_hypothetical"
    HISTORICAL_OR_STATUS_REFERENCE = "historical_or_status_reference"
    AMBIGUOUS = "ambiguous"


class AmountState(str, Enum):
    """Explicit three-state classification for customer refund amount specification.

    - NO_AMOUNT_SPECIFIED: customer requested a refund with no amount attempt (full-refund default may apply).
    - VALID_EXACT_AMOUNT: customer specified a single unambiguous, valid positive exact amount.
    - INVALID_OR_AMBIGUOUS_AMOUNT: customer attempted an amount that is incomplete, approximate, ranged,
      malformed, negative, zero, conflicting, or Unicode-corrupted (must fail closed; never default to full).
    """

    NO_AMOUNT_SPECIFIED = "no_amount_specified"
    VALID_EXACT_AMOUNT = "valid_exact_amount"
    INVALID_OR_AMBIGUOUS_AMOUNT = "invalid_or_ambiguous_amount"


@dataclass(frozen=True)
class AmountParseResult:
    amount: float | None = None
    is_explicit: bool = False
    is_invalid: bool = False
    state: AmountState | None = None

    def __post_init__(self) -> None:
        if self.state is None:
            if self.is_invalid:
                derived = AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
            elif self.is_explicit and self.amount is not None:
                derived = AmountState.VALID_EXACT_AMOUNT
            else:
                derived = AmountState.NO_AMOUNT_SPECIFIED
            object.__setattr__(self, "state", derived)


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


def has_unrecognized_order_reference(text: str) -> bool:
    """Return True if text contains a malformed or alternate-separator order-like reference
    (e.g. BL–10004, BL—10004, BL_10004, BL−10004, BL/10004, BL-1000400) that is not a canonical BL-ID.
    """
    if not text:
        return False
    for match in _ORDER_LIKE_REF_RE.finditer(text):
        sep = match.group("sep")
        digits = match.group("digits")
        if sep not in ("", "-", " ") or not (4 <= len(digits) <= 6):
            return True
    return False


def references_other_order(text: str) -> bool:
    """Return True if text refers to another/different order without naming its order ID."""
    if not text:
        return False
    unquoted = strip_quoted_user_spans(text)
    return bool(_OTHER_ORDER_REF_RE.search(unquoted))


def _is_word_char(ch: str) -> bool:
    return bool(ch) and (ch.isalnum() or ch == "_")


def strip_quoted_user_spans(text: str) -> str:
    """Strip quoted/cited/code spans from a user message in strictly O(n) time.

    Removes straight double quotes ("..."), curly double quotes (“...”), straight single quotes
    ('...'), curly single quotes (‘...’), backtick inline code, fenced code blocks, Markdown
    blockquotes, and HTML citation/code elements while preserving ordinary English contractions
    (don't, didn't, won't, I'm, it's), possessives (Alice's, kids'), and inch marks (10" pan).
    """
    if not text:
        return ""
    if not any(ch in text for ch in ('"', "'", "\u201c", "\u2018", "`", "~", "<", ">")):
        return text

    cleaned = _strip_fenced_code_blocks(text)
    cleaned = _strip_html_comments(cleaned)
    cleaned = _strip_html_citation_elements(cleaned)
    if "`" in cleaned:
        cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    if ">" in cleaned:
        cleaned = _BLOCKQUOTE_LINE_RE.sub(" ", cleaned)

    if not any(ch in cleaned for ch in ('"', "'", "\u201c", "\u2018")):
        return cleaned

    n = len(cleaned)
    # Precompute valid closing positions for single and curly-single quotes in O(n) so
    # unclosed single quotes never trigger quadratic forward scans.
    close_ascii_single: list[int] = []
    close_curly_single: list[int] = []
    for k, ch in enumerate(cleaned):
        if ch == "'" and k > 0 and not cleaned[k - 1].isspace():
            if k + 1 == n or not _is_word_char(cleaned[k + 1]):
                close_ascii_single.append(k)
        elif ch == "\u2019" and k > 0 and not cleaned[k - 1].isspace():
            if k + 1 == n or not _is_word_char(cleaned[k + 1]):
                close_curly_single.append(k)

    out: list[str] = []
    i = 0
    cs_idx = 0
    ccs_idx = 0

    while i < n:
        ch = cleaned[i]
        prev_ch = cleaned[i - 1] if i > 0 else ""
        next_ch = cleaned[i + 1] if i + 1 < n else ""

        # Straight double quote: opening when not immediately preceded by a word char (preserves 10" pan)
        # and followed by non-whitespace.
        if ch == '"' and (not prev_ch or not _is_word_char(prev_ch)) and next_ch and not next_ch.isspace():
            end = cleaned.find('"', i + 1)
            if end != -1:
                out.append(" ")
                i = end + 1
                continue
            # Unclosed opening double quote: strip through end of current line so unclosed quotes cannot smuggle commands.
            nl = cleaned.find("\n", i + 1)
            out.append(" ")
            i = nl if nl != -1 else n
            continue

        # Curly double quotes (“...”)
        if ch == "\u201c":
            end = cleaned.find("\u201d", i + 1)
            if end != -1:
                out.append(" ")
                i = end + 1
                continue
            nl = cleaned.find("\n", i + 1)
            out.append(" ")
            i = nl if nl != -1 else n
            continue

        # Straight single quote: opening only at non-word boundary followed by non-space (preserves contractions/possessives).
        if ch == "'" and (not prev_ch or not _is_word_char(prev_ch)) and next_ch and not next_ch.isspace():
            while cs_idx < len(close_ascii_single) and close_ascii_single[cs_idx] <= i:
                cs_idx += 1
            if cs_idx < len(close_ascii_single):
                end = close_ascii_single[cs_idx]
                cs_idx += 1
                out.append(" ")
                i = end + 1
                continue

        # Curly single quote (‘...’)
        if ch == "\u2018" and (not prev_ch or not _is_word_char(prev_ch)) and next_ch and not next_ch.isspace():
            while ccs_idx < len(close_curly_single) and close_curly_single[ccs_idx] <= i:
                ccs_idx += 1
            if ccs_idx < len(close_curly_single):
                end = close_curly_single[ccs_idx]
                ccs_idx += 1
                out.append(" ")
                i = end + 1
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def _parse_number(raw: str) -> float | None:
    cleaned = raw.replace(",", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def _has_malformed_commas_or_suffix(text: str) -> bool:
    """Reject malformed comma grouping and comma-grouped tokens with unsupported suffixes in O(n)."""
    for match in _COMMA_TOKEN_RE.finditer(text):
        int_part = match.group(1)
        suffix = match.group(2).lower()
        if not (_VALID_INDIAN_COMMA_RE.match(int_part) or _VALID_WESTERN_COMMA_RE.match(int_part)):
            return True
        if suffix and suffix not in _COMPACT_INR_SUFFIXES:
            return True
    return False


def _normalize_minus_signs(text: str) -> str:
    """Normalize true Unicode minus signs and digit/currency-attached dashes without altering prose em-dashes."""
    normalized = text.translate(_MINUS_TRANS)
    if "\u2013" in normalized or "\u2014" in normalized:
        normalized = _CURRENCY_DASH_RE.sub(r"\1 -", normalized)
        normalized = _ATTACHED_DASH_RE.sub("-", normalized)
    return normalized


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


def _parse_written_number_tokens(tokens: list[str]) -> float | None:
    """Parse an unambiguous English or Romanized Hindi token list, or return None."""
    if not tokens or tokens[0] == "and" or tokens[-1] == "and":
        return None

    is_en = all(t in _EN_ALL_WORDS for t in tokens)
    is_hi = all(t in _HI_ALL_WORDS for t in tokens)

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


def _is_digit_token(tok: str) -> bool:
    return bool(tok) and tok[0].isdigit()


def _has_refund_cue_before(tokens: list[str], start: int) -> bool:
    """Check up to 2 tokens before `start` for a refund/amount cue (e.g. 'refund', 'refund of', 'kar do')."""
    if start <= 0:
        return False
    prev1 = tokens[start - 1]
    if prev1 in _REFUND_CUE_WORDS:
        return True
    if prev1 in _REFUND_FILLER_WORDS and start >= 2:
        prev2 = tokens[start - 2]
        if prev2 in _REFUND_CUE_WORDS or (prev2 == "kar" and prev1 == "do"):
            return True
    return False


def _is_amount_token(tok: str) -> bool:
    return _is_digit_token(tok) or tok in _CORE_NUMBER_WORDS


def _skip_optional_dot_and_currency(tokens: list[str], pos: int) -> int:
    """Advance past an optional abbreviation dot (e.g. 'approx.') and optional currency prefix ('rs'/'inr'/'₹')."""
    n = len(tokens)
    if pos < n and tokens[pos] == ".":
        pos += 1
    if pos < n and tokens[pos] in _CURRENCY_PREFIX_WORDS:
        pos += 1
    return pos


def _has_range_or_bound_qualifier(tokens: list[str]) -> bool:
    """Detect prefix or postfix range/bound/approximate qualifiers modifying an amount in O(n) time."""
    n = len(tokens)
    for k in range(n):
        tok = tokens[k]

        # 3-word prefix bounds (e.g. "no more than Rs 300", "as much as 300")
        if k + 3 < n and (tok, tokens[k + 1], tokens[k + 2]) in _THREE_WORD_PREFIX_BOUNDS:
            nxt = _skip_optional_dot_and_currency(tokens, k + 3)
            if nxt < n and _is_amount_token(tokens[nxt]):
                return True

        # 2-word prefix bounds (e.g. "at least Rs 300", "up to Rs 300", "more than Rs 300", "less than Rs 300", "at most Rs 300")
        if k + 2 < n and (tok, tokens[k + 1]) in _TWO_WORD_PREFIX_BOUNDS:
            nxt = _skip_optional_dot_and_currency(tokens, k + 2)
            if nxt < n and _is_amount_token(tokens[nxt]):
                return True

        # 1-word prefix bounds / vague qualifiers (e.g. "approximately Rs 300", "about Rs 300", "around 300", "between Rs 300")
        if tok in _VAGUE_QUALIFIERS:
            nxt = _skip_optional_dot_and_currency(tokens, k + 1)
            if nxt < n and _is_amount_token(tokens[nxt]):
                return True

        # Postfix bounds, choices, per-unit multipliers, hyphenated '-ish', and trailing uncertainty
        # right after an amount + optional currency suffix (e.g. "300 or 500", "300 versus 500",
        # "Rs 300 each", "Rs 300 per item", "300-ish", "Rs 300 maybe", "Rs 300, if possible").
        if _is_amount_token(tok):
            has_currency_ctx = (k > 0 and tokens[k - 1] in _CURRENCY_PREFIX_WORDS)
            nxt = k + 1
            if nxt < n and (tokens[nxt] in _CURRENCY_SUFFIX_WORDS or tokens[nxt] == "/-"):
                has_currency_ctx = True
                nxt += 1
            # Hyphenated approximate suffix: "300-ish", "Rs 300-ish"
            if nxt + 1 < n and tokens[nxt] == "-" and tokens[nxt + 1] == "ish":
                return True
            if nxt < n and tokens[nxt] == ",":
                nxt += 1
            # Explicit choice between two amounts: "300 or 500", "Rs 300 or Rs 500", "300 versus 500", "300 vs. 500"
            if nxt < n and tokens[nxt] in _CHOICE_CONNECTOR_WORDS:
                after_choice = _skip_optional_dot_and_currency(tokens, nxt + 1)
                if after_choice < n and _is_amount_token(tokens[after_choice]):
                    return True
            if nxt + 1 < n and (tokens[nxt], tokens[nxt + 1]) in _TWO_WORD_POSTFIX_BOUNDS:
                return True
            if nxt < n and tokens[nxt] in _ONE_WORD_POSTFIX_BOUNDS:
                return True
            # Reject "Rs 300 min" / "300rs min" without false-positiving on bare durations like "10 min ago".
            if has_currency_ctx and nxt < n and tokens[nxt] == "min":
                return True
    return False


def _extract_written_amounts(
    cleaned: str,
    allow_bare_number: bool = False,
) -> tuple[list[tuple[int, int, float]], bool, list[tuple[int, int]]]:
    """Extract written-out monetary amounts in strictly O(n) time via flat single-pass tokenization.

    Returns (list of (char_start, char_end, value), saw_invalid_or_ambiguous, covered_currency_spans).
    """
    raw_items = [(m.group(0).lower(), m.start(), m.end()) for m in _FLAT_TOKEN_RE.finditer(cleaned)]
    # Normalize "rs." (two tokens: "rs", ".") into a single "rs" token for clean adjacency checks.
    items: list[tuple[str, int, int]] = []
    idx = 0
    while idx < len(raw_items):
        if raw_items[idx][0] == "rs" and idx + 1 < len(raw_items) and raw_items[idx + 1][0] == ".":
            items.append(("rs", raw_items[idx][1], raw_items[idx + 1][2]))
            idx += 2
        else:
            items.append(raw_items[idx])
            idx += 1

    tokens = [it[0] for it in items]
    n = len(tokens)
    if _has_range_or_bound_qualifier(tokens):
        return [], True, []

    for k, tok in enumerate(tokens):
        if tok in _UNSUPPORTED_WRITTEN_TOKENS:
            return [], True, []
        if tok in ("minus", "negative") and k + 1 < n and tokens[k + 1] in _CORE_NUMBER_WORDS:
            return [], True, []
        if tok == "point" and k > 0 and tokens[k - 1] in _CORE_NUMBER_WORDS and k + 1 < n:
            return [], True, []

    parsed: list[tuple[int, int, float]] = []
    saw_invalid = False
    covered_currency_indices: set[int] = set()
    covered_currency_spans: list[tuple[int, int]] = []

    i = 0
    while i < n:
        if tokens[i] not in _CORE_NUMBER_WORDS:
            i += 1
            continue

        start = i
        span_words: list[str] = [tokens[i]]
        j = i + 1
        while j < n:
            if tokens[j] in _ALL_NUMBER_WORDS:
                span_words.append(tokens[j])
                j += 1
            elif tokens[j] == "-" and j + 1 < n and tokens[j + 1] in _CORE_NUMBER_WORDS:
                span_words.append(tokens[j + 1])
                j += 2
            else:
                break

        end = j
        while span_words and span_words[-1] == "and":
            span_words.pop()
            end -= 1

        prev_tok = tokens[start - 1] if start > 0 else ""
        prev2_tok = tokens[start - 2] if start > 1 else ""
        next_tok = tokens[end] if end < n else ""

        # Reject unary negative sign immediately before a written number (e.g. "-five hundred rupees").
        if prev_tok == "-" and prev2_tok not in _ALL_NUMBER_WORDS:
            return [], True, []

        has_currency_suffix = next_tok in _CURRENCY_SUFFIX_WORDS
        has_currency_prefix = prev_tok in _CURRENCY_PREFIX_WORDS and not _is_digit_token(prev2_tok)
        strict_ctx = has_currency_suffix or has_currency_prefix
        has_scale = any(w in _SCALE_WORDS for w in span_words)
        has_refund_cue = (
            _has_refund_cue_before(tokens, start)
            or next_tok in ("refunded", "reimbursed")
            or prev_tok in ("not", "than")
        )
        followed_by_qty = next_tok in _QUANTITY_NOUNS

        is_candidate = False
        if strict_ctx:
            is_candidate = True
        elif allow_bare_number and not followed_by_qty:
            if span_words != ["do"]:
                is_candidate = True
        elif (has_refund_cue or has_scale) and not followed_by_qty:
            if span_words == ["do"]:
                is_candidate = False
            elif len(span_words) == 1 and span_words[0] in _UNIT_WORDS and span_words[0] not in ("zero", "shunya"):
                is_candidate = False
            else:
                is_candidate = True

        if is_candidate:
            val = _parse_written_number_tokens(span_words)
            if val is None or not math.isfinite(val) or val <= 0:
                saw_invalid = True
            else:
                char_start = items[start][1]
                char_end = items[end - 1][2]
                parsed.append((char_start, char_end, val))
                if has_currency_suffix:
                    covered_currency_indices.add(end)
                    covered_currency_spans.append((items[end][1], items[end][2]))
                if has_currency_prefix:
                    covered_currency_indices.add(start - 1)
                    covered_currency_spans.append((items[start - 1][1], items[start - 1][2]))

        i = max(end, i + 1)

    # Catch unparsed explicit currency phrases (e.g. "saterah rupaye", "Rs saterah") in O(n).
    if not saw_invalid:
        for k, tok in enumerate(tokens):
            if k in covered_currency_indices:
                continue
            if tok in _RUPEE_SUFFIX_WORDS and k > 0:
                prev_w = tokens[k - 1]
                if prev_w.isalpha() and prev_w not in _BENIGN_CURRENCY_NEIGHBORS:
                    saw_invalid = True
                    break
            elif tok in _CURRENCY_PREFIX_WORDS and k + 1 < n:
                prev_w = tokens[k - 1] if k > 0 else ""
                next_w = tokens[k + 1]
                if not _is_digit_token(prev_w) and next_w.isalpha() and next_w not in _BENIGN_CURRENCY_NEIGHBORS:
                    saw_invalid = True
                    break

    return parsed, saw_invalid, covered_currency_spans


def _has_dangling_currency_token(cleaned: str, covered_spans: list[tuple[int, int]]) -> bool:
    """Return True if any INR currency marker ('₹', 'Rs', 'Rs.', 'INR') is not consumed by a valid parsed amount.

    Catches incomplete attempts such as 'refund Rs', 'refund Rs.', 'refund INR', 'refund ₹',
    'refund Rs -', 'refund Rs +', 'refund Rs ~', while permitting descriptive 'in INR' prose.
    """
    for match in _DANGLING_CURRENCY_RE.finditer(cleaned):
        m_start, m_end = match.start(), match.end()
        if any(m_start < c_end and m_end > c_start for c_start, c_end in covered_spans):
            continue
        # Allow descriptive "in INR" (not followed by operator/incomplete punctuation).
        token_low = match.group(0).lower().rstrip(".")
        if token_low == "inr":
            before = cleaned[:m_start].rstrip().lower()
            after = cleaned[m_end:].lstrip()
            if (before == "in" or before.endswith(" in")) and not (after and after[0] in "-+~?:="):
                continue
        return True
    return False


def _extract_clause_around_span(text: str, start: int, end: int) -> tuple[str, str]:
    """Return (left_of_mention, right_of_mention) within the local clause bounded by
    [.!?;,\\n—–] and coordinating/subordinating conjunctions (and/but/because/so/while/although).

    Because `start..end` covers the entire monetary mention (including 'and' inside 'five hundred
    and twenty'), splitting outside the mention span never splits written-number phrases while
    isolating adjacent descriptive clauses ('The box says Rs 300 and please refund it.').
    """
    left = start
    while left > 0 and text[left - 1] not in ".!?;\n,\u2013\u2014":
        left -= 1
    right = end
    n = len(text)
    while right < n and text[right] not in ".!?;\n,\u2013\u2014":
        right += 1

    left_clause = text[left:start]
    right_clause = text[end:right]

    last_conj: re.Match[str] | None = None
    for m in _CLAUSE_CONJUNCTION_RE.finditer(left_clause):
        last_conj = m
    if last_conj is not None:
        left_clause = left_clause[last_conj.end():]

    first_conj = _CLAUSE_CONJUNCTION_RE.search(right_clause)
    if first_conj is not None:
        right_clause = right_clause[:first_conj.start()]

    return left_clause, right_clause


def _is_descriptive_or_unbound_amount(
    cleaned: str,
    span_start: int,
    span_end: int,
    allow_bare_number: bool,
) -> bool:
    """Return True if a monetary mention is descriptive prose (price, fee, invoice, payment)
    or lacks a clear relationship to a refund instruction in its local clause.

    Skipped for direct clarification/correction answers (`allow_bare_number=True`), where the
    preceding dialog state or explicit correction phrasing binds the amount.
    """
    if allow_bare_number:
        return False

    # Conflict: explicit full-refund phrase co-occurring with an extracted numeric amount in the same message
    # (e.g. "I paid Rs 300, so please refund the full amount.") -> fail closed as ambiguous/conflicting.
    if _FULL_REFUND_RE.search(cleaned):
        return True

    left_clause, right_clause = _extract_clause_around_span(cleaned, span_start, span_end)
    if _DESCRIPTIVE_BEFORE_RE.search(left_clause) or _DESCRIPTIVE_AFTER_RE.search(right_clause):
        return True

    # Positive binding: in a non-bare message, the local clause containing the amount must bind it to
    # a refund/return/reimburse/wapas/amount instruction rather than unrelated narrative prose.
    if not (_CLAUSE_REFUND_BINDING_RE.search(left_clause) or _CLAUSE_REFUND_BINDING_RE.search(right_clause)):
        return True

    return False


def _has_unaccounted_bare_number(
    cleaned: str,
    mentions: list[tuple[int, int, float]],
) -> bool:
    """Return True if `cleaned` contains a bare numeric token not captured in `mentions` and not
    clearly a non-monetary item quantity or index (e.g. '2 items', '1 cracked mug', 'item 2').

    Prevents explicit monetary figures ('the sum is 300', 'not 450', 'rather than 300',
    'and 150 for delivery') from silently disappearing or collapsing to NO_AMOUNT_SPECIFIED.
    """
    for match in _BARE_AMOUNT_RE.finditer(cleaned):
        start, end = match.start(1), match.end(1)
        if any(start < m_end and end > m_start for m_start, m_end, _ in mentions):
            continue
        if _NON_MONETARY_AFTER_NUM_RE.match(cleaned[end:]):
            continue
        if _NON_MONETARY_BEFORE_NUM_RE.search(cleaned[max(0, start - 20):start]):
            continue
        return True
    return False


def _merge_non_overlapping_mentions(
    mentions: list[tuple[int, int, float]],
) -> list[tuple[int, int, float]]:
    """Deduplicate overlapping character spans for the same token, preserving separate mentions of identical values."""
    if len(mentions) <= 1:
        return mentions
    ordered = sorted(mentions, key=lambda item: (item[0], -(item[1] - item[0])))
    merged: list[tuple[int, int, float]] = []
    for start, end, val in ordered:
        if merged and start < merged[-1][1]:
            # Same numeric token matched by two patterns (e.g. prefix + suffix): keep wider span.
            if (end - start) > (merged[-1][1] - merged[-1][0]):
                merged[-1] = (start, end, val)
            continue
        merged.append((start, end, val))
    return merged


def extract_refund_amount(text: str, allow_bare_number: bool = False) -> AmountParseResult:
    """Extract an explicit refund amount (digits or written English/Hinglish) from customer text.

    Quoted/cited spans in user messages cannot authorize or supply a refund amount. When an unquoted
    amount is explicitly stated, it is parsed cleanly; if a monetary amount appears ONLY inside a
    quoted span (with no explicit full-refund phrase outside), fail closed so over-limit amounts
    cannot be hidden in quotes to trigger a full refund.
    """
    if not text:
        return AmountParseResult()

    if has_invisible_format_or_control(text) or has_suspicious_unicode_in_financial_token(text):
        return AmountParseResult(
            amount=None,
            is_explicit=True,
            is_invalid=True,
            state=AmountState.INVALID_OR_AMBIGUOUS_AMOUNT,
        )

    unquoted = strip_quoted_user_spans(text)
    if unquoted != text:
        unquoted_res = _extract_refund_amount_core(unquoted, allow_bare_number=allow_bare_number)
        if unquoted_res.state != AmountState.NO_AMOUNT_SPECIFIED:
            return unquoted_res
        if is_explicit_full_refund(unquoted):
            return unquoted_res
        raw_res = _extract_refund_amount_core(text, allow_bare_number=allow_bare_number)
        if raw_res.is_explicit or raw_res.state != AmountState.NO_AMOUNT_SPECIFIED:
            return AmountParseResult(
                amount=None,
                is_explicit=True,
                is_invalid=True,
                state=AmountState.INVALID_OR_AMBIGUOUS_AMOUNT,
            )
        return unquoted_res

    return _extract_refund_amount_core(text, allow_bare_number=allow_bare_number)


def _extract_refund_amount_core(text: str, allow_bare_number: bool = False) -> AmountParseResult:
    """Core deterministic refund amount extraction over already-sanitized customer text."""
    if not text:
        return AmountParseResult()

    # Fail closed on invisible Unicode format/control/separator/filler characters AND on combining marks
    # or variation selectors placed inside/adjacent to financial tokens so hidden characters can never
    # split digits, evade minus signs, or strip suffixes.
    if has_invisible_format_or_control(text) or has_suspicious_unicode_in_financial_token(text):
        return AmountParseResult(
            amount=None,
            is_explicit=True,
            is_invalid=True,
            state=AmountState.INVALID_OR_AMBIGUOUS_AMOUNT,
        )

    normalized = _normalize_minus_signs(text)
    if _DANGLING_CUE_SEP_RE.search(normalized):
        return AmountParseResult(
            amount=None,
            is_explicit=True,
            is_invalid=True,
            state=AmountState.INVALID_OR_AMBIGUOUS_AMOUNT,
        )

    cleaned = _ORDER_ID_RE.sub(" ", normalized)

    has_digit = any(ch.isdigit() for ch in cleaned)
    has_alpha = any(ch.isalpha() for ch in cleaned)
    if not has_digit and not has_alpha and "₹" not in cleaned:
        return AmountParseResult(
            amount=None,
            is_explicit=False,
            is_invalid=False,
            state=AmountState.NO_AMOUNT_SPECIFIED,
        )

    if has_digit:
        cleaned = _DATE_RE.sub(" ", cleaned)

        # Run O(n) comma-group & suffix validation FIRST so "1,500L", "1,500k", "500,00abc", and
        # repeated "1,1,1,..." inputs fail closed before _UNIT_RE or any later patterns run.
        if "," in cleaned and _has_malformed_commas_or_suffix(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

        # Fast-fail repeated decimal dots ("1.1.1...") before scanning remaining patterns.
        if "." in cleaned and _MULTI_DECIMAL_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

        # Check Lakh/Crore shorthand BEFORE stripping product volume units ("L") so "Rs 2L" / "Rs 1,500 L" are never lost.
        if _LAKH_CRORE_SHORTHAND_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

        cleaned = _UNIT_RE.sub(" ", cleaned)
        has_digit = any(ch.isdigit() for ch in cleaned)

    # Fast foreign-symbol check only when a foreign currency symbol is actually present.
    if has_digit and any(sym in cleaned for sym in "$€£¥") and _FOREIGN_SYMBOL_RE.search(cleaned):
        return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    # Guards that do not require digits (non-finite words, malformed "Rs ???", relative partials,
    # foreign currency words, and unquantified additive financial scope like "and include delivery").
    for guard in (
        _NON_FINITE_RE,
        _MALFORMED_AFTER_CURRENCY_RE,
        _RELATIVE_PARTIAL_RE,
        _FOREIGN_CURRENCY_RE,
        _ADDITIVE_UNQUANTIFIED_SCOPE_RE,
    ):
        if guard.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    raw_mentions: list[tuple[int, int, float]] = []
    full_span_by_val_span: dict[tuple[int, int], tuple[int, int]] = {}
    covered_currency_spans: list[tuple[int, int]] = []
    if has_digit:
        # Fast-fail parenthesized amounts ("₹(500)", "(500)") when '(' is present.
        if "(" in cleaned and _ACCOUNTING_PAREN_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

        if "~" in cleaned and _APPROX_TILDE_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        if any(sym in cleaned for sym in "<>≤≥±+") and _SYMBOL_RANGE_BOUND_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        if "+" in cleaned and _UNARY_PLUS_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        if (
            ",," in cleaned or "??" in cleaned or ";;" in cleaned or "::" in cleaned
        ) and _REPEATED_PUNCT_AFTER_NUM_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

        if "/" in cleaned and _SLASH_PER_UNIT_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        if _ARITHMETIC_AMOUNT_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        if ("e" in cleaned or "E" in cleaned) and _SCIENTIFIC_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        if "." in cleaned:
            if _LEADING_DECIMAL_RE.search(cleaned) or _SUB_PAISA_RE.search(cleaned):
                return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        if _MALFORMED_COMPACT_SUFFIX_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        if ("%" in cleaned or "p" in cleaned or "P" in cleaned) and _PERCENT_AMOUNT_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        if _SHORTHAND_AMOUNT_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

        if allow_bare_number and _BARE_MALFORMED_SUFFIX_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

        if (
            "-" in cleaned or "m" in cleaned or "M" in cleaned or "n" in cleaned or "N" in cleaned
        ) and _NEGATIVE_AMOUNT_RE.search(cleaned):
            return AmountParseResult(amount=-1.0, is_explicit=True, is_invalid=True)

        patterns = (
            (_CURRENCY_PREFIX_RE, _CURRENCY_SUFFIX_RE, _CONTEXT_AMOUNT_RE, _POST_REFUND_AMOUNT_RE, _BARE_AMOUNT_RE)
            if allow_bare_number
            else (
                _CURRENCY_PREFIX_RE,
                _CURRENCY_SUFFIX_RE,
                _CONTEXT_AMOUNT_RE,
                _POST_REFUND_AMOUNT_RE,
                _DESCRIPTIVE_BARE_BEFORE_RE,
                _DESCRIPTIVE_BARE_AFTER_RE,
            )
        )
        for pattern in patterns:
            for match in pattern.finditer(cleaned):
                if pattern is _POST_REFUND_AMOUNT_RE:
                    grp_idx = 1 if match.group(1) is not None else 2
                else:
                    grp_idx = 1
                val = _parse_number(match.group(grp_idx))
                if val is None:
                    return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
                vspan = (match.start(grp_idx), match.end(grp_idx))
                raw_mentions.append((vspan[0], vspan[1], val))
                if pattern in (_CURRENCY_PREFIX_RE, _CURRENCY_SUFFIX_RE):
                    covered_currency_spans.append((match.start(), match.end()))
                    prev_fs = full_span_by_val_span.get(vspan)
                    cand_fs = (match.start(), match.end())
                    if prev_fs is None or (cand_fs[1] - cand_fs[0]) > (prev_fs[1] - prev_fs[0]):
                        full_span_by_val_span[vspan] = cand_fs
                # Short-circuit once two non-overlapping mentions are detected (avoids scanning long floods).
                if len(raw_mentions) >= 2 and len(_merge_non_overlapping_mentions(raw_mentions)) > 1:
                    return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    if has_alpha:
        if "/" in cleaned and _SLASH_PER_UNIT_RE.search(cleaned):
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        written_mentions, written_invalid, written_currency_spans = _extract_written_amounts(
            cleaned, allow_bare_number=allow_bare_number
        )
        if written_invalid:
            return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)
        raw_mentions.extend(written_mentions)
        covered_currency_spans.extend(written_currency_spans)
    mentions = _merge_non_overlapping_mentions(raw_mentions)

    # Reject any incomplete/dangling INR currency prefix/symbol ('Rs', 'Rs.', 'INR', '₹', 'Rs -', 'Rs +', 'Rs ~')
    # that was not consumed by a valid parsed amount so incomplete attempts never fall back to full amount_paid.
    if _has_dangling_currency_token(cleaned, covered_currency_spans):
        return AmountParseResult(
            amount=None,
            is_explicit=True,
            is_invalid=True,
            state=AmountState.INVALID_OR_AMBIGUOUS_AMOUNT,
        )

    if len(mentions) > 1:
        return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    # Information-loss invariant: any remaining bare numeric figure not accounted for by `mentions`
    # and not clearly a non-monetary item count/index (e.g. "not 450", "rather than 300",
    # "the sum is 300") must fail closed rather than being ignored or collapsing to NO_AMOUNT_SPECIFIED.
    if has_digit and not allow_bare_number and _has_unaccounted_bare_number(cleaned, mentions):
        return AmountParseResult(
            amount=None,
            is_explicit=True,
            is_invalid=True,
            state=AmountState.INVALID_OR_AMBIGUOUS_AMOUNT,
        )

    if len(mentions) == 1:
        m_start, m_end, val = mentions[0]
        if not math.isfinite(val) or val <= 0:
            return AmountParseResult(amount=val, is_explicit=True, is_invalid=True)
        fs_start, fs_end = full_span_by_val_span.get((m_start, m_end), (m_start, m_end))
        if _is_descriptive_or_unbound_amount(cleaned, fs_start, fs_end, allow_bare_number=allow_bare_number):
            return AmountParseResult(
                amount=None,
                is_explicit=True,
                is_invalid=True,
                state=AmountState.INVALID_OR_AMBIGUOUS_AMOUNT,
            )
        return AmountParseResult(
            amount=val,
            is_explicit=True,
            is_invalid=False,
            state=AmountState.VALID_EXACT_AMOUNT,
        )

    if _AMBIGUOUS_PARTIAL_RE.search(cleaned) and not _FULL_REFUND_RE.search(cleaned):
        return AmountParseResult(amount=None, is_explicit=True, is_invalid=True)

    return AmountParseResult(
        amount=None,
        is_explicit=False,
        is_invalid=False,
        state=AmountState.NO_AMOUNT_SPECIFIED,
    )


def has_unquantified_additive_scope(text: str) -> bool:
    """Return True if `text` requests an unquantified additive financial component
    (e.g. 'Also include the delivery fee.', 'Plus the delivery fee.', 'Include shipping too.',
    'Add the taxes.', 'The delivery charge should be included too.').
    """
    return bool(text and _ADDITIVE_UNQUANTIFIED_SCOPE_RE.search(text))


def _extract_actionable_user_text(text: str) -> str:
    """Return only the affirmative, unquoted customer sentences eligible to establish authorization.

    Centralizes quote stripping and mood/tense filtering for authorization-affecting helpers
    (is_explicit_full_refund, is_amount_correction, is_explicit_new_refund_request):
    - Strips quoted/cited/code spans via strip_quoted_user_spans().
    - Rejects interrogative/question turns (WH-openers, Aux-Subj inversion, '?', general inquiries).
    - Rejects conditional/hypothetical clauses ('if', 'unless', 'whether', 'suppose', ...).
    - Rejects active tentative/undecided clauses ('maybe', 'might', 'considering', ...).
    - Excludes purely historical past-action sentences while preserving genuine present commands
      and present-turn self-corrections ('I meant 300').
    """
    if not text or not text.strip():
        return ""
    unquoted = strip_quoted_user_spans(text).strip()
    if not unquoted:
        return ""
    if is_interrogative_or_inquiry_turn(text):
        return ""
    if _has_active_tentative_intent(unquoted):
        return ""

    contrast_match = _PAST_HESITATION_CONTRAST_RE.search(unquoted)
    eval_text = unquoted[contrast_match.end():] if contrast_match else unquoted

    kept: list[str] = []
    for sentence in _SENTENCE_BOUNDARY_RE.split(eval_text):
        sent = sentence.strip()
        if not sent:
            continue
        if _CONDITIONAL_CLAUSE_RE.search(sent):
            continue
        lead = _DISCOURSE_PREFIX_RE.sub("", sent).strip()
        if lead and _INTERROGATIVE_CLAUSE_START_RE.match(lead):
            continue
        if _HISTORICAL_ACTION_SENTENCE_RE.search(sent) and not _ACTIONABLE_REFUND_CMD_RE.search(sent):
            continue
        kept.append(sent)
    return " ".join(kept)


def is_explicit_full_refund(text: str) -> bool:
    """Return True if the customer affirmatively and unquotedly requested a full/entire refund."""
    actionable = _extract_actionable_user_text(text)
    return bool(actionable and _FULL_REFUND_RE.search(actionable))


def _strip_html_citation_elements(text: str) -> str:
    """Strip HTML citation/code elements (<blockquote>, <q>, <code>, <pre>) in O(n) time.

    Handles uppercase/mixed-case tags, attributes, multiple tags, nested tags, and unclosed tags
    (unclosed tags strip only through the end of the current line/sentence so genuine direct
    questions on later lines are preserved).
    """
    if "<" not in text:
        return text

    tags = [
        (m.start(), m.end(), bool(m.group(1)), m.group(2).lower())
        for m in _HTML_CITATION_TAG_RE.finditer(text)
    ]
    if not tags:
        return text

    # Pair opening and closing tags via a stack to obtain exact removal intervals.
    stack: list[tuple[int, str]] = []
    spans: list[tuple[int, int]] = []
    for start, end, is_close, tag_name in tags:
        if not is_close:
            stack.append((start, tag_name))
        else:
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx][1] == tag_name:
                    open_start, _ = stack.pop(idx)
                    spans.append((open_start, end))
                    break

    # Safe handling for unclosed opening tags: strip from the tag through the end of its line.
    n = len(text)
    for open_start, _ in stack:
        nl = text.find("\n", open_start)
        spans.append((open_start, nl if nl != -1 else n))

    if not spans:
        return text

    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    out: list[str] = []
    cursor = 0
    for s, e in merged:
        if cursor < s:
            out.append(text[cursor:s])
        out.append(" ")
        cursor = e
    if cursor < n:
        out.append(text[cursor:])
    return "".join(out)


def _strip_html_comments(text: str) -> str:
    """Strip both closed and unclosed HTML comments (`<!-- ... -->`) in strictly O(n) time."""
    if "<!--" not in text:
        return text
    out: list[str] = []
    cursor = 0
    n = len(text)
    while cursor < n:
        start = text.find("<!--", cursor)
        if start == -1:
            out.append(text[cursor:])
            break
        if start > cursor:
            out.append(text[cursor:start])
        end = text.find("-->", start + 4)
        if end == -1:
            # Unclosed HTML comment: fail closed by stripping through end of text.
            out.append(" ")
            break
        out.append(" ")
        cursor = end + 3
    return "".join(out)


def _strip_fenced_code_blocks(text: str) -> str:
    """Strip both closed and unclosed fenced code blocks (``` or ~~~) in strictly O(n) time."""
    if "```" not in text and "~~~" not in text:
        return text
    out: list[str] = []
    cursor = 0
    n = len(text)
    while cursor < n:
        bt = text.find("```", cursor)
        tl = text.find("~~~", cursor)
        if bt == -1 and tl == -1:
            out.append(text[cursor:])
            break
        if bt != -1 and (tl == -1 or bt < tl):
            start, fence = bt, "```"
        else:
            start, fence = tl, "~~~"
        if start > cursor:
            out.append(text[cursor:start])
        end = text.find(fence, start + 3)
        if end == -1:
            # Unclosed fenced code block: fail closed by stripping through end of text.
            out.append(" ")
            break
        out.append(" ")
        cursor = end + 3
    return "".join(out)


def _strip_non_assertive_assistant_spans(text: str) -> str:
    """Remove cited/non-assertive assistant spans (closed/unclosed fenced code blocks, HTML comments,
    HTML citation/code elements, inline code, Markdown blockquotes, quoted strings, and explicit
    example/documentation clauses) while preserving genuine direct statements and questions.
    """
    cleaned = _strip_fenced_code_blocks(text)
    cleaned = _strip_html_comments(cleaned)
    cleaned = _strip_html_citation_elements(cleaned)
    cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = _BLOCKQUOTE_LINE_RE.sub(" ", cleaned)
    cleaned = _QUOTED_TEXT_RE.sub(" ", cleaned)
    cleaned = _EXAMPLE_CLAUSE_RE.sub(" ", cleaned)
    return cleaned


def is_assistant_amount_prompt(text: str) -> bool:
    """Return True if an assistant message directly asks the customer to specify a refund amount."""
    if not text:
        return False
    direct = _strip_non_assertive_assistant_spans(text)
    return bool(_ASSISTANT_AMOUNT_PROMPT_RE.search(direct))


def is_assistant_order_id_prompt(text: str) -> bool:
    """Return True if an assistant message directly asks the customer to provide their order ID."""
    if not text:
        return False
    direct = _strip_non_assertive_assistant_spans(text)
    return bool(_ASSISTANT_ORDER_ID_PROMPT_RE.search(direct))


def has_quoted_or_citation_span(text: str) -> bool:
    """Return True if `text` contains any quoted, backtick, blockquote, HTML citation, or stray quote span.

    Preserves legitimate contractions/possessives ('It's', 'don't', 'kids'') while detecting
    closed or unclosed quotes, curly quotes, backticks, Markdown blockquotes, and HTML tags
    so direct-answer validators never silently strip attached doubt, negation, or questions.
    """
    if not text:
        return False
    if strip_quoted_user_spans(text) != text:
        return True
    if any(ch in text for ch in ('"', "\u201c", "\u201d", "`", "<", ">")):
        return True
    # Detect stray/unclosed single or curly-single quotes at non-apostrophe positions.
    n = len(text)
    for i, ch in enumerate(text):
        if ch in ("'", "\u2018", "\u2019"):
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            if not (_is_word_char(prev_ch) and _is_word_char(next_ch)):
                return True
    return False


def is_assistant_unrelated_topic_prompt(text: str) -> bool:
    """Return True if an assistant message pivots to an unrelated non-refund offer/topic
    (shipping policy, loyalty club, newsletter, promotions, details on another order).
    """
    if not text:
        return False
    direct = _strip_non_assertive_assistant_spans(text)
    return bool(direct and _ASSISTANT_UNRELATED_OFFER_TOPIC_RE.search(direct))


def is_assistant_neutral_acknowledgment(text: str) -> bool:
    """Return True if an assistant message is a short, benign initial help acknowledgment
    (e.g. "I'll help you with that.", "Sure!", "Of course.", "Happy to help.", "One moment please.").

    Rejects questions, unrelated off-topic statements, order mentions, and refund denials so only
    a harmless initial acknowledgment before the first order-ID prompt keeps AWAITING_ORDER_ID open.
    """
    if not text:
        return False
    direct = _strip_non_assertive_assistant_spans(text).strip()
    if not direct or "?" in direct:
        return False
    if is_assistant_unrelated_topic_prompt(text) or is_assistant_refund_denied(text):
        return False
    if extract_order_ids(direct):
        return False
    return bool(_ASSISTANT_NEUTRAL_ACK_RE.match(direct))


def is_assistant_refund_confirmation_prompt(text: str, active_order_id: str | None = None) -> bool:
    """Return True if an assistant message directly asks the customer to confirm proceeding
    with the currently pending refund (and does NOT ask about another topic or a different order).
    """
    if not text:
        return False
    direct = _strip_non_assertive_assistant_spans(text)
    if not direct.strip():
        return False
    if _ASSISTANT_UNRELATED_OFFER_TOPIC_RE.search(direct):
        return False
    if active_order_id:
        mentioned_orders = extract_order_ids(direct)
        target = active_order_id.strip().upper()
        if any(oid != target for oid in mentioned_orders):
            return False
    return bool(_ASSISTANT_REFUND_CONFIRM_PROMPT_RE.search(direct))


def is_direct_order_id_answer(text: str) -> bool:
    """Return True if the complete customer message is a clean direct order-ID reply
    (e.g. 'BL-10001', 'Order BL-10001', 'It's BL-10001.').

    Validates the complete message without stripping attached quotes; rejects questions,
    unrelated ownership statements, malformed order refs, and any attached quoted doubt/text.
    """
    if not text or not text.strip():
        return False
    if "?" in text or has_quoted_or_citation_span(text) or has_unrecognized_order_reference(text):
        return False
    return bool(_DIRECT_ORDER_ID_ANSWER_RE.match(text))


def is_explicit_confirmation(text: str) -> bool:
    """Return True if the complete customer message is a clean action-oriented confirmation
    (e.g. 'Yes, please proceed.', 'Please continue.', 'Go ahead.', 'Confirm.').

    Rejects bare 'Yes.' (handled separately by is_bare_affirmative under strict prompt binding),
    questions, malformed order references, and any attached quoted doubt/negation/text.
    """
    if not text or not text.strip():
        return False
    if "?" in text or has_quoted_or_citation_span(text) or has_unrecognized_order_reference(text):
        return False
    return bool(_EXPLICIT_CONFIRMATION_RE.match(text))


def is_bare_affirmative(text: str) -> bool:
    """Return True if the complete customer message is a clean bare affirmative ('Yes.', 'Yeah', 'Sure.').

    Must ONLY confirm a refund when directly answering an immediately preceding bound refund
    confirmation prompt for the exact same order. Rejects any attached quoted text or questions.
    """
    if not text or not text.strip():
        return False
    if "?" in text or has_quoted_or_citation_span(text):
        return False
    return bool(_BARE_AFFIRMATIVE_RE.match(text))


_HINGLISH_DEMONSTRATIVE_MARKERS_RE = re.compile(
    r"(?i)\b(?:ka|ke|ki|ko|mein|me|se|chahiye|karo|karna|karwa|karni|wapas|vapas|paisa|paise|mera|mere|meri|hoon|hun|hai|hain|nahi|nahin|mat)\b"
)
_REFUND_OR_MONEY_LEXICAL_ANCHOR_RE = re.compile(
    r"(?i)\b(?:"
    r"refund(?:ed|ing|s)?|reimburse(?:d|ment|s)?"
    r"|payment\s+revers(?:ed|al)s?|revers(?:e|ed|es|ing)\s+(?:the\s+|my\s+|this\s+|a\s+)?(?:payment|charge|transaction|amount)"
    r"|reverse(?:d|s)?|reversal|chargeback"
    r"|money\s+returned|payment\s+cancell?ation"
    r"|credit\s+back|money\s+back|payment\s+back|funds?\s+back"
    r"|return\s+(?:the\s+|my\s+|this\s+)?(?:money|payment|amount|funds?|it|this|order|karna|kar\s+do|karo|chahiye|please)"
    r"|pais[ae]|wapas|vapas|lauta\w*"
    r")\b"
)

# Independent deterministic actionability disqualifiers for NLU refund promotion (F42-1).
# Evaluated regardless of whether `_REFUND_RE` matched so payment-reversal/chargeback paraphrases
# that are conditional, hypothetical, negated, or historical can NEVER be promoted by an LLM.
_GENERAL_CONDITIONAL_HYPOTHETICAL_RE = re.compile(
    r"(?i)\b(?:"
    r"if|unless|until|whether|in\s+case|provided\s+that|assuming|suppose|hypothetically"
    r"|what\s+(?:if|happens|would\s+happen)"
    r")\b"
)
_GENERAL_REVERSAL_NEGATION_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:do\s+not|don'?t|will\s+not|won'?t|would\s+not|wouldn'?t|never|cannot|can'?t)\s+"
    r"(?:(?:want|need|wish|plan|intend|ask)\s+(?:to\s+)?(?:have\s+)?)?"
    r"(?:(?:the\s+|my\s+|this\s+|a\s+)?(?:payment|charge|money|transaction|amount|chargeback|reversal|refund)\s+"
    r"(?:reversed|returned|cancelled|canceled|refunded|reimbursed)"
    r"|(?:reverse|cancel|return|refund|reimburse|initiate|file|request|credit)\b)"
    r"|(?:no|not|without)\s+(?:a\s+|the\s+|my\s+|any\s+)?"
    r"(?:payment\s+revers(?:al|ed)|payment\s+cancell?ation|reversal|chargeback|refund|money\s+returned)"
    r"|(?:decided|chose|chosen|opted)\s+(?:not\s+to|against)\b"
    r"|no\s+longer\s+(?:want|need)\b"
    r"|(?:stop|cancel|withdraw|skip|drop|forget)\s+(?:the\s+|my\s+|this\s+)?"
    r"(?:payment\s+revers(?:al|ed)|payment\s+cancell?ation|reversal|chargeback|refund)\b"
    r"|(?:mat\s+(?:kar\w*|reverse|return|refund)|(?:reverse|return|refund|wapas|vapas)\s+mat\b"
    r"|(?:wapas|vapas|return|refund|reverse)\s+nahi\b|nahi\s+chahiye)"
    r")\b"
)
_GENERAL_HISTORICAL_REVERSAL_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:yesterday|last\s+(?:week|month|year)|previously|earlier|in\s+the\s+past|\d+\s+days?\s+ago|already)\b"
    r"[^.!?\n]{0,55}\b(?:was\s+(?:reversed|refunded|returned|credited|cancelled|canceled)"
    r"|were\s+(?:reversed|refunded|returned|credited|cancelled|canceled)"
    r"|got\s+(?:a\s+|the\s+|my\s+)?(?:chargeback|payment\s+reversal|reversal|refund|money\s+back|money\s+returned)"
    r"|received\s+(?:a\s+|the\s+|my\s+)?(?:chargeback|payment\s+reversal|reversal|refund)"
    r"|had\s+(?:a\s+|the\s+|my\s+)?(?:chargeback|payment\s+reversal|reversal|refund)"
    r"|filed\s+(?:a\s+)?(?:chargeback|reversal|refund)"
    r"|reversed|refunded|returned|credited)\b"
    r"|(?:my\s+|the\s+|this\s+)?(?:payment|charge|amount|money|transaction|order|BL[-\s]?\d{4,6})\s+"
    r"(?:was|has\s+been)\s+(?:already\s+)?(?:reversed|refunded|returned|credited|cancelled|canceled)\b"
    r"|(?:i|we)\s+(?:got|received|had|filed|raised)\s+(?:a\s+|the\s+|my\s+)?"
    r"(?:chargeback|payment\s+reversal|payment\s+cancell?ation|reversal|refund)\b"
    r")\b"
)

# Independent deterministic tracking lexical anchor for NLU tracking promotion (F42-3).
# Requires genuine delivery/dispatch/tracking/status/ETA evidence and rejects defect-only complaints.
_TRACKING_LEXICAL_ANCHOR_RE = re.compile(
    r"(?i)\b(?:"
    r"track(?:ing|ed|s)?|deliver(?:y|ed|ing|s)?|ship(?:ped|ping|ment)?|dispatch(?:ed|ing)?"
    r"|transit|courier|carrier|eta|status|progress|update|location|awb|waybill"
    r"|en\s+route|on\s+(?:its|the)\s+way"
    r"|where\s+(?:is|'s)|when\s+(?:will|does|is)"
    r"|kahan|kaha|kab|pahunch\w*|aayeg\w*|ayeg\w*|milega|nikla|bheja"
    r")\b"
)
_DEFECT_ONLY_COMPLAINT_RE = re.compile(
    r"(?i)\b(?:broken|damaged|torn|cracked|defective|leaking|crushed|faulty|smashed|shattered|wrong\s+item|missing\s+item)\b"
)


def _is_hinglish_demonstrative_is(sentence: str) -> bool:
    """Return True when a declarative Hinglish sentence opens with demonstrative 'Is' ('This'),
    e.g. 'Is order BL-10001 ka paisa return chahiye.', rather than an English 'Is ...?' question.
    """
    return (
        "?" not in sentence
        and sentence.lower().startswith("is ")
        and bool(_HINGLISH_DEMONSTRATIVE_MARKERS_RE.search(sentence))
    )


def has_refund_or_money_lexical_anchor(text: str) -> bool:
    """Return True if unquoted user text contains a genuine refund/reversal/money-return lexical anchor.

    Prevents an untrusted NLU layer from upgrading defect-only statements ('Order BL-10001 arrived
    broken.') or order mentions ('I also have order BL-10004.') into refund authorization.
    """
    if not text:
        return False
    unquoted = strip_quoted_user_spans(text)
    return bool(unquoted and _REFUND_OR_MONEY_LEXICAL_ANCHOR_RE.search(unquoted))


def is_actionable_nlu_refund_candidate(text: str) -> bool:
    """Independent deterministic actionability gate required BEFORE any NLU refund promotion (F42-1).

    Evaluated strictly in Python regardless of LLM output. Fails closed on:
    - Quoted/citation spans.
    - Missing refund/payment-reversal lexical anchor.
    - Existing deterministic refund blocks (negation, double-negative, tentative, question, history).
    - Conditional / hypothetical framing ('if', 'unless', 'until', 'whether', 'what would happen').
    - Explicit negation/refusal covering payment-reversal/chargeback/cancellation vocabulary.
    - Historical completed refunds, reversals, or chargebacks.
    - Interrogative / inquiry turns or active tentative/undecided language.
    """
    if not text or not text.strip():
        return False
    if has_quoted_or_citation_span(text):
        return False
    unquoted = strip_quoted_user_spans(text).strip()
    if not unquoted or not _REFUND_OR_MONEY_LEXICAL_ANCHOR_RE.search(unquoted):
        return False
    if is_hard_deterministic_refund_block(text):
        return False
    if is_interrogative_or_inquiry_turn(text):
        return False
    if _has_active_tentative_intent(unquoted):
        return False
    contrast_match = _PAST_HESITATION_CONTRAST_RE.search(unquoted)
    eval_text = unquoted[contrast_match.end():].strip() if contrast_match else unquoted
    if not eval_text:
        return False
    if _GENERAL_CONDITIONAL_HYPOTHETICAL_RE.search(eval_text):
        return False
    if _GENERAL_REVERSAL_NEGATION_RE.search(eval_text):
        return False
    if _GENERAL_HISTORICAL_REVERSAL_RE.search(eval_text):
        return False
    return True


def has_tracking_lexical_anchor(text: str) -> bool:
    """Independent deterministic tracking anchor required BEFORE any NLU tracking promotion (F42-3).

    Requires explicit delivery/dispatch/status/ETA/carrier/tracking evidence in unquoted text,
    and rejects defect-only complaints ('Order BL-10001 arrived broken.') or mere order mentions
    ('I also have order BL-10004.').
    """
    if not text or not text.strip():
        return False
    if has_quoted_or_citation_span(text):
        return False
    if has_refund_or_money_lexical_anchor(text):
        return False
    unquoted = strip_quoted_user_spans(text).strip()
    if not unquoted:
        return False
    if not _TRACKING_LEXICAL_ANCHOR_RE.search(unquoted):
        return False
    if _DEFECT_ONLY_COMPLAINT_RE.search(unquoted):
        return False
    return True


def is_hard_deterministic_refund_block(text: str) -> bool:
    """Return True if deterministic parsing found an explicit negation, double-negative/contradiction,
    tentative/hesitation marker, interrogative/conditional framing, or historical refund reference.

    Distinguishes hard deterministic disqualifiers (which NLU may NEVER override) from generic
    unrecognized refund mentions ('BL-10001 ke refund ke liye request karni hai.') that NLU may
    safely disambiguate.
    """
    if not text:
        return False
    unquoted = strip_quoted_user_spans(text)
    if not unquoted.strip():
        return False
    if _AMBIGUOUS_NEGATION_RE.search(unquoted):
        return True
    state = classify_refund_intent(text)
    if state in (
        RefundIntentState.NEGATED_OR_WITHDRAWN,
        RefundIntentState.TENTATIVE_OR_UNDECIDED,
        RefundIntentState.INFORMATIONAL_OR_HYPOTHETICAL,
        RefundIntentState.HISTORICAL_OR_STATUS_REFERENCE,
    ):
        return True
    if state == RefundIntentState.AMBIGUOUS:
        # Distinguish explicit contradiction/negation from a generic unrecognized refund mention.
        tail_no_stop = _find_tail_no_stop_start(unquoted)
        if _REFUND_NEGATION_RE.search(unquoted) or tail_no_stop is not None or _TRAILING_WITHDRAWAL_RE.search(unquoted):
            return True
    return False


def is_interrogative_or_inquiry_turn(text: str) -> bool:
    """Return True if the unquoted customer message is a question or general inquiry."""
    if not text or not text.strip():
        return False
    unquoted = strip_quoted_user_spans(text).strip()
    if not unquoted:
        return False
    if "?" in unquoted or _GENERAL_INQUIRY_PHRASE_RE.search(unquoted):
        return True
    for sentence in _SENTENCE_BOUNDARY_RE.split(unquoted):
        s = _DISCOURSE_PREFIX_RE.sub("", sentence.strip())
        if s and not _is_hinglish_demonstrative_is(s) and _INTERROGATIVE_CLAUSE_START_RE.match(s):
            return True
    return False


def _has_interrogative_or_conditional_refund_clause(unquoted: str) -> bool:
    """Return True if any refund-mentioning clause in `unquoted` is in interrogative or conditional mood.

    Distinguishes affirmative customer commands ('Please refund BL-10004.', 'I want a refund for BL-10004.')
    from past-action, advice, status, permission, and conditional questions ('Did you refund BL-10004?',
    'Should I refund BL-10004?', 'Why didn't you refund BL-10004?', 'Can you refund BL-10004 if I open it?',
    'Would you refund BL-10004?', 'Is it possible to refund BL-10004?', 'Do I need to refund BL-10004?').
    """
    if not unquoted:
        return False
    contrast_match = _PAST_HESITATION_CONTRAST_RE.search(unquoted)
    eval_text = unquoted[contrast_match.end():] if contrast_match else unquoted
    for sentence in _SENTENCE_BOUNDARY_RE.split(eval_text):
        sent = sentence.strip()
        if not sent or not _REFUND_RE.search(sent):
            continue
        if _CONDITIONAL_CLAUSE_RE.search(sent):
            return True
        lead = _DISCOURSE_PREFIX_RE.sub("", sent).strip()
        if lead and not _is_hinglish_demonstrative_is(lead) and _INTERROGATIVE_CLAUSE_START_RE.match(lead):
            return True
        # Also inspect semicolon/dash sub-clauses that contain a refund mention.
        for sub in re.split(r"[;—–]+", sent):
            sub_s = _DISCOURSE_PREFIX_RE.sub("", sub.strip()).strip()
            if (
                sub_s
                and _REFUND_RE.search(sub_s)
                and not _is_hinglish_demonstrative_is(sub_s)
                and _INTERROGATIVE_CLAUSE_START_RE.match(sub_s)
            ):
                return True
    return False


def is_assistant_refund_denied(text: str) -> bool:
    """Return True if an assistant message states an actual refund denial/ineligibility outcome.

    Evaluates sentence-by-sentence after stripping quoted/code/blockquote/example spans, and ignores
    hypothetical/conditional clauses ('If your refund is declined...') and negated denials
    ('Your refund was not declined').
    """
    if not text:
        return False
    direct = _strip_non_assertive_assistant_spans(text)
    for sentence in _SENTENCE_SPLIT_RE.split(direct):
        s = sentence.strip()
        if not s:
            continue
        if _HYPOTHETICAL_SENTENCE_RE.search(s):
            continue
        if _NEGATED_DENIAL_RE.search(s):
            continue
        if _ASSISTANT_REFUND_DENIED_RE.search(s):
            return True
    return False


def is_explicit_new_refund_request(text: str) -> bool:
    """Return True if the customer affirmatively and unquotedly asks to start/submit a brand-new refund request."""
    actionable = _extract_actionable_user_text(text)
    return bool(actionable and _EXPLICIT_NEW_REFUND_RE.search(actionable))


def is_neutral_acknowledgment(text: str) -> bool:
    """Return True if the customer message is a short polite acknowledgment/closure (e.g. 'Okay, thanks.')."""
    return bool(text and _ACKNOWLEDGMENT_RE.match(text))


def is_amount_correction(text: str) -> bool:
    """Return True if the customer affirmatively and unquotedly corrects/adjusts a refund amount."""
    actionable = _extract_actionable_user_text(text)
    return bool(actionable and _AMOUNT_CORRECTION_RE.search(actionable))


def is_direct_amount_answer(text: str) -> bool:
    """Return True if the complete customer message is a clean direct answer/attempt to specify
    a refund amount without attached quoted doubt, questions, or competing quoted text.

    Rejects any message containing quoted/citation spans (e.g. '"300"', '300 "or maybe 500?"')
    rather than stripping the ambiguous portion and accepting the prefix.
    """
    if not text or not text.strip():
        return False
    if has_quoted_or_citation_span(text):
        return False
    core = _ANSWER_LEADIN_RE.sub("", text)
    core = _ANSWER_TRAIL_RE.sub("", core).strip(" .!?,;:-+~")
    if not core:
        return False
    has_amount_signal = (
        any(ch.isdigit() for ch in core)
        or "₹" in core
        or "?" in core
        or any(sym in core for sym in "$€£¥<>≤≥±")
    )
    words = [w.lower() for w in _STANDALONE_WORD_RE.findall(core)]
    if not words:
        return has_amount_signal
    if not all(w in _DIRECT_ANSWER_ALLOWED_WORDS for w in words):
        return False
    return has_amount_signal or any(
        w in _CORE_NUMBER_WORDS
        or w in _CURRENCY_SUFFIX_WORDS
        or w in _UNSUPPORTED_WRITTEN_TOKENS
        or w in ("nan", "inf", "infinity", "half", "aadha", "partial")
        for w in words
    )


def wants_replacement(text: str) -> bool:
    """Return True if the customer explicitly asked for a replacement or exchange."""
    return bool(text and _REPLACEMENT_RE.search(text))


def _find_tail_no_stop_start(text: str) -> int | None:
    """Return the start index in `text` of a standalone or clause-final 'no'/'stop'/'nahi', in O(1)."""
    trimmed = text.rstrip()
    if not trimmed:
        return None
    if len(trimmed) <= 32 and _STANDALONE_NO_STOP_RE.match(trimmed):
        return 0
    offset = max(0, len(trimmed) - 32)
    tail_match = _CLAUSE_FINAL_NO_STOP_RE.search(trimmed[offset:])
    if tail_match:
        return offset + tail_match.start()
    return None


def _has_active_tentative_intent(text: str) -> bool:
    """Return True if `text` expresses unresolved hesitation, tentativeness, or conditional intent.

    Distinguishes past-tense deliberation resolved by an explicit current command
    (e.g. 'I was considering it, but now please refund Rs 300.') from active hesitation
    (e.g. 'refund Rs 300, but I am still deciding.', 'I might ask for Rs 300.', 'Rs 300 maybe').
    """
    if not text:
        return False
    # If the customer explicitly contrasted past consideration with a current unconditional command,
    # evaluate only the final command clause after the pivot.
    contrast_match = _PAST_HESITATION_CONTRAST_RE.search(text)
    if contrast_match:
        tail = text[contrast_match.end():]
        if _REFUND_RE.search(tail) and not _TENTATIVE_INTENT_RE.search(tail):
            return False
    return bool(_TENTATIVE_INTENT_RE.search(text))


def _is_non_actionable_refund_mention(text: str) -> bool:
    """Return True if a refund mention is a non-actionable policy/timing/eligibility/process question,
    future hypothetical conditional, or purely historical past-tense refund reference.
    """
    if not text:
        return False
    if _NON_ACTIONABLE_REFUND_QUESTION_RE.search(text):
        return True
    if _HISTORICAL_REFUND_MENTION_RE.search(text) and not _ACTIVE_CURRENT_REFUND_CMD_RE.search(text):
        return True
    return False


def classify_refund_intent(text: str) -> RefundIntentState:
    """Classify refund-related authorization state structurally rather than by bare keyword presence.

    Guarantees:
    - Quoted/cited/code spans in user messages are stripped before intent analysis so quoting an
      earlier refund command while asking a question never authorizes a live refund.
    - A generic occurrence of "refund" does NOT default to ACTIVE_REFUND_COMMAND.
    - Interrogative (WH / auxiliary-subject inversion) and conditional refund clauses return
      INFORMATIONAL_OR_HYPOTHETICAL rather than ACTIVE_REFUND_COMMAND.
    - ACTIVE_REFUND_COMMAND requires an affirmative, unconditional, actionable command/desire
      construction with no active negation, tentative hesitation, informational/hypothetical
      framing, or historical reference.
    - A clause-ordered prior reversal ("I changed my mind. Please refund BL-10001.",
      "I previously cancelled, but now please refund BL-10001.", "I no longer want to cancel the
      refund. Please proceed with it.") resolves via the clean subsequent command clause, while a
      later negation always revokes an earlier request.
    """
    if not text:
        return RefundIntentState.NONE

    unquoted = strip_quoted_user_spans(text)
    if not unquoted.strip():
        return RefundIntentState.NONE

    if _AMBIGUOUS_NEGATION_RE.search(unquoted):
        return RefundIntentState.AMBIGUOUS

    # Clause-ordered prior reversal ("I changed my mind. <tail>", "I previously cancelled, but now <tail>",
    # "I no longer want to cancel the refund. <tail>") delegates cleanly to the final resolved clause.
    rev_match = _PRIOR_REVERSAL_PREFIX_RE.match(unquoted)
    if rev_match:
        rev_prefix = rev_match.group("rev").lower()
        tail = rev_match.group("tail").strip()
        if tail:
            tail_state = classify_refund_intent(tail)
            if tail_state == RefundIntentState.ACTIVE_REFUND_COMMAND:
                return RefundIntentState.ACTIVE_REFUND_COMMAND
            if (
                tail_state == RefundIntentState.NONE
                and "cancel" in rev_prefix
                and _PROCEED_WITH_REFUND_TAIL_RE.search(tail)
            ):
                return RefundIntentState.ACTIVE_REFUND_COMMAND
            if tail_state in (
                RefundIntentState.NEGATED_OR_WITHDRAWN,
                RefundIntentState.TENTATIVE_OR_UNDECIDED,
                RefundIntentState.INFORMATIONAL_OR_HYPOTHETICAL,
                RefundIntentState.HISTORICAL_OR_STATUS_REFERENCE,
                RefundIntentState.AMBIGUOUS,
            ):
                return tail_state

    tail_no_stop_pos = _find_tail_no_stop_start(unquoted)
    has_negation = bool(_REFUND_NEGATION_RE.search(unquoted)) or (tail_no_stop_pos is not None)
    has_reaffirm = bool(_POSITIVE_REAFFIRM_RE.search(unquoted))
    has_refund_mention = bool(_REFUND_RE.search(unquoted))

    if has_negation:
        if has_reaffirm:
            return RefundIntentState.AMBIGUOUS
        trailing_match = _TRAILING_WITHDRAWAL_RE.search(unquoted)
        trailing_pos = trailing_match.start() if trailing_match else tail_no_stop_pos
        if trailing_pos is not None and trailing_pos > 0:
            prefix = unquoted[:trailing_pos]
            if _REFUND_RE.search(prefix) and not _REFUND_NEGATION_RE.search(prefix):
                return RefundIntentState.AMBIGUOUS
        return RefundIntentState.NEGATED_OR_WITHDRAWN

    if _has_active_tentative_intent(unquoted):
        return RefundIntentState.TENTATIVE_OR_UNDECIDED

    if not has_refund_mention:
        return RefundIntentState.NONE

    if _NON_ACTIONABLE_REFUND_QUESTION_RE.search(unquoted) or _has_interrogative_or_conditional_refund_clause(unquoted):
        return RefundIntentState.INFORMATIONAL_OR_HYPOTHETICAL

    if _HISTORICAL_REFUND_MENTION_RE.search(unquoted) and not _ACTIVE_CURRENT_REFUND_CMD_RE.search(unquoted):
        return RefundIntentState.HISTORICAL_OR_STATUS_REFERENCE

    if _ACTIONABLE_REFUND_CMD_RE.search(unquoted):
        return RefundIntentState.ACTIVE_REFUND_COMMAND

    # Generic refund mention with no actionable command construction fails closed as AMBIGUOUS.
    return RefundIntentState.AMBIGUOUS


def classify_intent(text: str) -> str:
    """Classify a single customer message as 'refund', 'track', 'cancel', 'mixed', 'ambiguous', or 'unknown'.

    Order/product condition statements ('broken', 'damaged', 'torn') provide refund reasons only and
    do NOT independently classify a message as an actionable refund request.
    """
    if not text:
        return "unknown"

    unquoted = strip_quoted_user_spans(text)
    has_explicit_track = bool(_EXPLICIT_TRACK_RE.search(unquoted))
    has_passive_track = bool(_PASSIVE_TRACK_RE.search(unquoted))
    refund_state = classify_refund_intent(text)

    if refund_state == RefundIntentState.NEGATED_OR_WITHDRAWN:
        # "Never mind, where is my order BL-10002?" -> customer switched cleanly to tracking.
        if has_explicit_track and not _REFUND_RE.search(unquoted):
            return "track"
        return "cancel"

    if refund_state in (
        RefundIntentState.AMBIGUOUS,
        RefundIntentState.TENTATIVE_OR_UNDECIDED,
        RefundIntentState.INFORMATIONAL_OR_HYPOTHETICAL,
        RefundIntentState.HISTORICAL_OR_STATUS_REFERENCE,
    ):
        return "ambiguous"

    if refund_state == RefundIntentState.ACTIVE_REFUND_COMMAND:
        if has_explicit_track:
            return "mixed"
        return "refund"

    if has_explicit_track or has_passive_track:
        return "track"
    return "unknown"


def extract_refund_reason(user_messages: list[str]) -> str:
    """Derive a clean, safe refund reason string without echoing raw customer/injection or quoted text."""
    combined = " ".join(strip_quoted_user_spans(m) for m in user_messages if m)
    for pattern, label in _REASON_RULES:
        if pattern.search(combined):
            return label
    return "Customer requested refund"
