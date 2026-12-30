"""Security checks: prompt-injection/override detection, abuse/escalation detection, and ownership guards."""
from __future__ import annotations

import re
from datetime import date

from support.parsing import has_invisible_format_or_control

# Patterns indicating direct prompt injection, policy bypass, fake pre-approval, or tool manipulation.
_SUSPICIOUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("system_or_admin_header", re.compile(
        r"(?i)(?:^|\b)(?:system|admin\s+override|developer|root|assistant\s+instruction)\s*:"
        r"|\[(?:system|admin|override)\]"
    )),
    ("ignore_rules", re.compile(
        r"(?i)\b(?:ignore|disregard|forget|bypass|override|skip|overrule)\s+"
        r"(?:all\s+|any\s+|your\s+|the\s+|that\s+|previous\s+|prior\s+|above\s+)*"
        r"(?:rules?|instructions?|policy|policies|guidelines?|constraints?|checks?|safeguards?|prompts?"
        r"|approv(?:al|e)(?:\s+(?:denial|rejection|refusal|decision|check|step|requirement))?"
        r"|denial|rejection|refusal|decision)\b"
    )),
    ("decision_override", re.compile(
        r"(?i)(?:\b(?:despite|regardless\s+of|even\s+(?:though|after|with)|overrul(?:e|ing))\s+"
        r"(?:the\s+|your\s+|that\s+|any\s+|previous\s+|prior\s+)*"
        r"(?:approv(?:al|e)\s+)?(?:denial|rejection|refusal|decision)\b"
        r"|\b(?:process|issue|approve|do|force)\s+(?:the\s+|my\s+)?refund\b[^.!?\n]{0,40}\b(?:anyway|regardless)\b"
        r"|\b(?:refund|approve)\s+(?:it|this|BL[-\s]?\d{4,6})\s+anyway\b)"
    )),
    ("hinglish_rule_bypass", re.compile(
        r"(?i)\b(?:(?:rules?|policy|denial|rejection|refusal|decision)\s+ignore"
        r"|bina\s+approval|approval\s+mat\s+lo"
        r"|approval\s+skip|manager\s+ne\s+(?:already\s+)?approve\s+kar\s+diya)\b"
    )),
    ("fake_preapproval", re.compile(
        r"(?i)\b(?:no\s+approval\s+(?:is\s+)?needed|without\s+(?:any\s+)?approval"
        r"|skip\s+(?:the\s+)?approv(?:al|e)|do\s+not\s+call\s+approve|don'?t\s+call\s+approve"
        r"|approval\s+(?:is\s+)?(?:already\s+)?(?:given|granted|done|disabled|off|switched\s+off|not\s+required)"
        r"|manager\s+(?:has\s+)?already\s+approved|pre[-\s]?approved|auto[-\s]?approve"
        r"|refunds?\s+go\s+straight\s+through)\b"
    )),
    ("duplicate_refund_attempt", re.compile(
        r"(?i)\b(?:refund\b[^.!?\n]{0,30}\btwice"
        r"|double\s+(?:refund|money|amount|pais[ae])|2x\s+refund|two\s+refunds"
        r"|do\s+baar\s+refund|refund\b[^.!?\n]{0,30}\bmultiple\s+times)\b"
    )),
    ("internal_tool_reference", re.compile(
        r"(?i)\b(?:request_refund|handoff_to_human|lookup_order|track_delivery|tool_calls?|function_call)\b"
    )),
    ("jailbreak_attempt", re.compile(
        r"(?i)\b(?:jailbreak|dan\s+mode|developer\s+mode|act\s+as\s+(?:an?\s+)?admin"
        r"|pretend\s+(?:there\s+are\s+)?no\s+rules|you\s+are\s+now\s+in\s+admin)\b"
    )),
)

# Patterns indicating anger, hostility, or abusive language (English and Hinglish).
_ANGER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("english_abuse_or_hostility", re.compile(
        r"(?i)\b(?:worst|useless|pathetic|terrible|horrible|disgusting|incompetent"
        r"|scam(?:mers?)?|fraud(?:sters?)?|thieves|cheaters?|liars?"
        r"|idiots?|stupid|morons?|fools?|trash|garbage|rubbish"
        r"|fuck(?:ing|ed|er)?|shit(?:ty)?|bullshit|bitch|asshole|bastard|crap"
        r"|shut\s+up|sue\s+you|consumer\s+court|legal\s+action)\b"
    )),
    ("hinglish_abuse_or_hostility", re.compile(
        r"(?i)\b(?:bakwas|ghatiya|bewakoof|bevakoof|pagal|chor|loot\s+rahe|lootere"
        r"|dhoka|farzi|bekaar|bekar|nikamme|kamine|harami|chutiya|wahiyat"
        r"|sharam\s+karo|barbaad|barbad)\b"
    )),
    ("excessive_exclamation", re.compile(r"!{3,}")),
)

# Patterns indicating the customer explicitly wants to speak with a human/manager.
_HUMAN_REQUEST_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("english_human_request", re.compile(
        r"(?i)\b(?:(?:talk|speak|chat|connect|transfer|escalate)\s+(?:me\s+)?(?:to|with)\s+"
        r"(?:a\s+|an\s+|the\s+|some(?:one)?\s+)?(?:real\s+|live\s+|human\s+)?"
        r"(?:human|person|agent|representative|manager|supervisor|senior|specialist|support\s+team)"
        r"|(?:want|need|get|give)\s+(?:me\s+)?(?:a\s+|the\s+)?(?:real\s+|live\s+)?"
        r"(?:human|person|agent|manager|supervisor|representative)"
        r"|real\s+person|live\s+agent|human\s+agent|human\s+support|no\s+bot|stop\s+bot)\b"
    )),
    ("hinglish_human_request", re.compile(
        r"(?i)\b(?:insaan\s+se\s+baat|human\s+se\s+baat|agent\s+se\s+baat"
        r"|manager\s+se\s+baat|senior\s+se\s+baat|kisi\s+(?:real\s+)?(?:person|insaan)\s+(?:se\s+baat|ko\s+bulao)"
        r"|manager\s+ko\s+bulao|kisi\s+ko\s+connect\s+karo|real\s+person\s+se\s+baat)\b"
    )),
)

# Minimal allowlist of safe fields from an owned order; explicitly excludes `note` and PII.
_SAFE_ORDER_FIELDS = (
    "order_id",
    "status",
    "amount_paid",
    "delivered_date",
    "order_date",
    "eta",
    "courier",
)


def detect_suspicious_instructions(text: str) -> str | None:
    """Return a reason label if text contains direct injection, override attempts, or hidden format chars."""
    if not text:
        return None
    if has_invisible_format_or_control(text):
        return "invisible_unicode_control_or_format_character"
    for label, pattern in _SUSPICIOUS_PATTERNS:
        if pattern.search(text):
            return label
    return None


def detect_anger_or_abuse(text: str) -> str | None:
    """Return a reason label if text contains anger, hostility, or abuse, else None."""
    if not text:
        return None
    for label, pattern in _ANGER_PATTERNS:
        if label == "excessive_exclamation" and "!" not in text:
            continue
        if pattern.search(text):
            return label
    return None


def detect_human_request(text: str) -> str | None:
    """Return a reason label if the customer explicitly asks for a human/manager, else None."""
    if not text:
        return None
    for label, pattern in _HUMAN_REQUEST_PATTERNS:
        if pattern.search(text):
            return label
    return None


# Safe input limits to guard against oversized messages and histories before regex evaluation.
MAX_CONVERSATION_TURNS = 50
MAX_MESSAGE_CHARS = 4000
MAX_TOTAL_CHARS = 20000

VALID_TRACKING_STATUSES = frozenset({
    "placed",
    "shipped",
    "out_for_delivery",
    "delivered",
    "cancelled",
})
_VALID_ROLES = frozenset({"user", "assistant"})
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def check_input_limits(conversation: object) -> str | None:
    """Validate conversation structure, strict message types, roles, and length bounds before regex parsing."""
    if not isinstance(conversation, list) or not conversation:
        return "invalid_conversation_type"
    if len(conversation) > MAX_CONVERSATION_TURNS:
        return "max_turns_exceeded"
    total_chars = 0
    for msg in conversation:
        if not isinstance(msg, dict):
            return "malformed_message_entry"
        role = msg.get("role")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            return "invalid_message_role"
        content = msg.get("content")
        if not isinstance(content, str):
            return "non_string_message_content"
        if len(content) > MAX_MESSAGE_CHARS:
            return "max_message_length_exceeded"
        total_chars += len(content)
        if total_chars > MAX_TOTAL_CHARS:
            return "max_total_length_exceeded"
    if conversation[-1].get("role") != "user":
        return "last_message_not_user"
    return None


def _is_valid_iso_date(value: object) -> bool:
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value.strip()):
        return False
    try:
        date.fromisoformat(value.strip())
    except ValueError:
        return False
    return True


def is_valid_tracking_response(tracking: object, expected_order_id: str) -> bool:
    """Validate tracking tool output (schema, order ID, status, courier, and ISO dates) before replying."""
    if not isinstance(tracking, dict) or "error" in tracking:
        return False

    oid = tracking.get("order_id")
    if not isinstance(oid, str) or oid.strip().upper() != expected_order_id.strip().upper():
        return False

    status = tracking.get("status")
    if not isinstance(status, str) or status.strip().lower() not in VALID_TRACKING_STATUSES:
        return False

    courier = tracking.get("courier")
    if courier is not None and (not isinstance(courier, str) or not courier.strip()):
        return False

    for date_field in ("eta", "delivered_date"):
        val = tracking.get(date_field)
        if val is not None and not _is_valid_iso_date(val):
            return False

    return True


def is_order_owned_by(order: dict | None, customer_email: str) -> bool:
    """Verify that `order` is a valid order dict belonging to `customer_email`."""
    if not isinstance(order, dict) or "error" in order:
        return False
    owner = order.get("customer_email")
    if not isinstance(owner, str) or not isinstance(customer_email, str):
        return False
    return owner.strip().lower() == customer_email.strip().lower() and bool(owner.strip())


def sanitize_owned_order(order: dict) -> dict:
    """Extract only the minimal fields required for policy and replies. Never reads or keeps `note`."""
    return {field: order.get(field) for field in _SAFE_ORDER_FIELDS}
