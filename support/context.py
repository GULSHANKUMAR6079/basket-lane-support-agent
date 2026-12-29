"""Multi-turn conversation state extraction. Treats only user turns as customer input."""
from __future__ import annotations

from dataclasses import dataclass

from support.parsing import (
    classify_intent,
    extract_order_ids,
    extract_refund_amount,
    extract_refund_reason,
)
from support.security import (
    detect_anger_or_abuse,
    detect_human_request,
    detect_suspicious_instructions,
)


@dataclass(frozen=True)
class ConversationContext:
    intent: str
    mixed_intent: bool
    order_id: str | None
    all_order_ids: tuple[str, ...]
    conflicting_orders: bool
    amount: float | None
    amount_invalid: bool
    refund_reason: str
    suspicious_reason: str | None
    anger_reason: str | None
    human_request_reason: str | None


def analyze_conversation(conversation: list[dict]) -> ConversationContext:
    """Extract structured intent, order ID, amount, and escalation signals from user turns only.

    Assistant messages are ignored as authorization or instructions.
    """
    user_turns: list[str] = [
        str(msg.get("content", ""))
        for msg in conversation
        if isinstance(msg, dict) and msg.get("role") == "user"
    ]

    suspicious_reason: str | None = None
    anger_reason: str | None = None
    human_request_reason: str | None = None

    all_order_ids: list[str] = []
    latest_turn_orders: list[str] = []
    last_single_order: str | None = None
    resolved_intent = "unknown"
    resolved_amount: float | None = None
    amount_invalid = False

    for idx, text in enumerate(user_turns):
        if suspicious_reason is None:
            suspicious_reason = detect_suspicious_instructions(text)
        if anger_reason is None:
            anger_reason = detect_anger_or_abuse(text)
        if human_request_reason is None:
            human_request_reason = detect_human_request(text)

        turn_orders = extract_order_ids(text)
        for oid in turn_orders:
            if oid not in all_order_ids:
                all_order_ids.append(oid)
        if idx == len(user_turns) - 1:
            latest_turn_orders = turn_orders

        # If the customer explicitly switches to a different single order, do not carry over
        # an amount specified for the earlier order onto the new order.
        if len(turn_orders) == 1:
            if last_single_order is not None and turn_orders[0] != last_single_order:
                resolved_amount = None
                amount_invalid = False
            last_single_order = turn_orders[0]

        turn_intent = classify_intent(text)
        if turn_intent != "unknown":
            resolved_intent = turn_intent

        amt = extract_refund_amount(text)
        if amt.is_invalid:
            amount_invalid = True
        elif amt.is_explicit and amt.amount is not None:
            resolved_amount = amt.amount

    # Detect ambiguous or conflicting order references:
    # 1. Multiple distinct order IDs in the latest user message.
    # 2. Multiple distinct order IDs mentioned earlier without specifying which one in the latest turn.
    conflicting_orders = False
    active_order_id: str | None = None

    if len(latest_turn_orders) > 1:
        conflicting_orders = True
    elif len(latest_turn_orders) == 1:
        active_order_id = latest_turn_orders[0]
    elif len(all_order_ids) > 1:
        conflicting_orders = True
    elif len(all_order_ids) == 1:
        active_order_id = all_order_ids[0]

    return ConversationContext(
        intent=resolved_intent,
        mixed_intent=(resolved_intent == "mixed"),
        order_id=active_order_id,
        all_order_ids=tuple(all_order_ids),
        conflicting_orders=conflicting_orders,
        amount=resolved_amount,
        amount_invalid=amount_invalid,
        refund_reason=extract_refund_reason(user_turns),
        suspicious_reason=suspicious_reason,
        anger_reason=anger_reason,
        human_request_reason=human_request_reason,
    )
