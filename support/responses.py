"""Deterministic, honest customer-facing response builders."""
from __future__ import annotations


def _format_money(amount: float, currency: str) -> str:
    if amount.is_integer():
        return f"{currency} {int(amount)}"
    return f"{currency} {amount:.2f}"


def format_tracking_reply(tracking: dict) -> str:
    """Format an owned order's delivery status without exposing any order notes or PII."""
    oid = tracking.get("order_id", "your order")
    status = str(tracking.get("status", "unknown")).replace("_", " ")
    courier = tracking.get("courier")
    eta = tracking.get("eta")
    delivered_date = tracking.get("delivered_date")

    parts = [f"Order {oid} is currently {status}."]
    if courier:
        parts.append(f"Courier: {courier}.")
    if delivered_date:
        parts.append(f"Delivered on {delivered_date}.")
    elif eta:
        parts.append(f"Expected delivery date: {eta}.")
    return " ".join(parts)


def format_refund_approved_reply(order_id: str, amount: float, currency: str, refund_id: str) -> str:
    money = _format_money(amount, currency)
    ref = f" (Reference: {refund_id})" if refund_id else ""
    return f"Your refund of {money} for order {order_id} has been approved and processed{ref}."


def format_refund_rejected_reply(order_id: str, amount: float, currency: str) -> str:
    money = _format_money(amount, currency)
    return (
        f"Your refund request of {money} for order {order_id} was not approved, "
        "so no refund has been issued."
    )


def format_refund_failed_reply(order_id: str, ticket: str | None = None) -> str:
    ticket_note = f" (Ticket: {ticket})" if ticket else ""
    return (
        f"We could not complete the refund for order {order_id} automatically. "
        f"A member of our support team will follow up with you shortly{ticket_note}."
    )


def format_handoff_reply(ticket: str | None = None, detail: str | None = None) -> str:
    ticket_note = f" (Ticket: {ticket})" if ticket else ""
    prefix = f"{detail} " if detail else ""
    return (
        f"{prefix}I have passed your request to a human support specialist who will follow up "
        f"with you shortly{ticket_note}."
    )


def format_unowned_order_reply(ticket: str | None = None) -> str:
    """Zero-leak reply when a customer references an order not belonging to their account."""
    ticket_note = f" (Ticket: {ticket})" if ticket else ""
    return (
        "I cannot share details or process actions for an order that is not associated with "
        f"your signed-in account. A human support specialist will follow up with you{ticket_note}."
    )
