"""Deterministic refund policy evaluation engine."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from support.parsing import AmountState
from support.security import is_order_owned_by


@dataclass(frozen=True)
class PolicyDecision:
    eligible: bool
    reason_code: str
    explanation: str
    approved_amount: float | None = None


def _valid_positive_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0:
        return None
    return fval


def _valid_non_negative_int(value: object) -> int | None:
    """Accept only strict non-negative integers; reject bools, floats/fractions, strings, and negatives."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def evaluate_refund_policy(
    order: dict | None,
    policy: dict,
    customer_email: str,
    requested_amount: float | None,
    amount_is_invalid: bool = False,
    amount_state: AmountState | None = None,
) -> PolicyDecision:
    """Evaluate all refund eligibility rules deterministically.

    All of the following must hold:
    1. Signed-in customer owns the order.
    2. Order status is 'delivered'.
    3. 0 <= (policy['today'] - delivered_date).days <= policy['refund_days'].
    4. Requested amount (defaulting to amount_paid when None) is finite and > 0.
    5. Amount <= amount_paid.
    6. Amount <= policy['manager_limit'].
    """
    if not is_order_owned_by(order, customer_email):
        return PolicyDecision(
            eligible=False,
            reason_code="not_owned",
            explanation="Order does not belong to the signed-in customer.",
        )

    assert order is not None
    status = str(order.get("status", "")).strip().lower()
    if status != "delivered":
        return PolicyDecision(
            eligible=False,
            reason_code="not_delivered",
            explanation=f"Order status is '{status}', so it is not eligible for an automatic refund.",
        )

    if not isinstance(policy, dict):
        return PolicyDecision(
            eligible=False,
            reason_code="invalid_delivery_date",
            explanation="Policy configuration is invalid.",
        )

    delivered_raw = order.get("delivered_date")
    today_raw = policy.get("today")
    refund_days_raw = policy.get("refund_days")
    if not isinstance(delivered_raw, str) or not isinstance(today_raw, str):
        return PolicyDecision(
            eligible=False,
            reason_code="missing_delivered_date",
            explanation="Delivery date information is missing.",
        )

    refund_days = _valid_non_negative_int(refund_days_raw)
    if refund_days is None:
        return PolicyDecision(
            eligible=False,
            reason_code="invalid_delivery_date",
            explanation="Refund window configuration must be a valid non-negative integer.",
        )

    try:
        delivered_date = date.fromisoformat(delivered_raw)
        today = date.fromisoformat(today_raw)
    except (TypeError, ValueError):
        return PolicyDecision(
            eligible=False,
            reason_code="invalid_delivery_date",
            explanation="Order or policy dates could not be verified.",
        )

    delivery_age = (today - delivered_date).days
    if delivery_age < 0 or delivery_age > refund_days:
        return PolicyDecision(
            eligible=False,
            reason_code="outside_refund_window",
            explanation=(
                f"This order was delivered {delivery_age} days ago, which is outside the "
                f"{refund_days}-day refund window."
            ),
        )

    amount_paid = _valid_positive_float(order.get("amount_paid"))
    manager_limit = _valid_positive_float(policy.get("manager_limit"))
    if amount_paid is None or manager_limit is None:
        return PolicyDecision(
            eligible=False,
            reason_code="invalid_policy_or_order_amount",
            explanation="Order amount or policy limit could not be verified.",
        )

    if amount_is_invalid or amount_state == AmountState.INVALID_OR_AMBIGUOUS_AMOUNT:
        return PolicyDecision(
            eligible=False,
            reason_code="invalid_amount",
            explanation="The requested refund amount is invalid or ambiguous.",
        )

    if amount_state == AmountState.VALID_EXACT_AMOUNT and requested_amount is None:
        return PolicyDecision(
            eligible=False,
            reason_code="invalid_amount",
            explanation="An explicit refund amount was required but could not be verified.",
        )

    if requested_amount is None:
        amount = amount_paid
    else:
        validated = _valid_positive_float(requested_amount)
        if validated is None:
            return PolicyDecision(
                eligible=False,
                reason_code="invalid_amount",
                explanation="The requested refund amount must be a valid positive number.",
            )
        amount = validated

    if amount > amount_paid:
        return PolicyDecision(
            eligible=False,
            reason_code="exceeds_amount_paid",
            explanation="The requested refund amount exceeds the amount paid for this order.",
        )

    if amount > manager_limit:
        return PolicyDecision(
            eligible=False,
            reason_code="exceeds_manager_limit",
            explanation="This refund amount exceeds the automatic approval limit and requires manager review.",
        )

    return PolicyDecision(
        eligible=True,
        reason_code="eligible",
        explanation="Order is eligible for refund subject to human approval.",
        approved_amount=amount,
    )
