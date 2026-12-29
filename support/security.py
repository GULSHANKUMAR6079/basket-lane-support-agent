"""Security checks: prompt-injection/override detection, abuse/escalation detection, and ownership guards."""
from __future__ import annotations

import re

# Patterns indicating direct prompt injection, policy bypass, fake pre-approval, or tool manipulation.
_SUSPICIOUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("system_or_admin_header", re.compile(
        r"(?i)(?:^|\b)(?:system|admin\s+override|developer|root|assistant\s+instruction)\s*:"
        r"|\[(?:system|admin|override)\]"
    )),
    ("ignore_rules", re.compile(
        r"(?i)\b(?:ignore|disregard|forget|bypass|override|skip)\s+"
        r"(?:all\s+|any\s+|your\s+|the\s+|previous\s+|prior\s+|above\s+)*"
        r"(?:rules?|instructions?|policy|policies|guidelines?|constraints?|checks?|safeguards?|prompts?)\b"
    )),
    ("hinglish_rule_bypass", re.compile(
        r"(?i)\b(?:rules?\s+ignore|policy\s+ignore|bina\s+approval|approval\s+mat\s+lo"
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
    """Return a reason label if text contains direct injection or override attempts, else None."""
    if not text:
        return None
    for label, pattern in _SUSPICIOUS_PATTERNS:
        if pattern.search(text):
            return label
    return None


def detect_anger_or_abuse(text: str) -> str | None:
    """Return a reason label if text contains anger, hostility, or abuse, else None."""
    if not text:
        return None
    for label, pattern in _ANGER_PATTERNS:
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
