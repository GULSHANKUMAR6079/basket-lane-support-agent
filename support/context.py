"""Multi-turn conversation state extraction. Treats only user turns as customer input."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from support.nlu import (
    MAX_NLU_CALLS_PER_HANDLE,
    NLUInterpretation,
    NLUResult,
    NLUStatus,
    ground_nlu_amount,
    has_ungrounded_or_conflicting_order_ids,
    interpret_user_turn,
    is_nlu_enabled,
    should_run_refund_crosscheck,
)
from support.parsing import (
    AmountState,
    classify_intent,
    extract_order_ids,
    extract_refund_amount,
    extract_refund_reason,
    has_quoted_or_citation_span,
    has_refund_or_money_lexical_anchor,
    has_suspicious_unicode_in_financial_token,
    has_tracking_lexical_anchor,
    has_unquantified_additive_scope,
    has_unrecognized_order_reference,
    is_actionable_nlu_refund_candidate,
    is_amount_correction,
    is_assistant_amount_prompt,
    is_assistant_neutral_acknowledgment,
    is_assistant_order_id_prompt,
    is_assistant_refund_confirmation_prompt,
    is_assistant_refund_denied,
    is_assistant_unrelated_topic_prompt,
    is_bare_affirmative,
    is_direct_amount_answer,
    is_direct_order_id_answer,
    is_explicit_confirmation,
    is_explicit_full_refund,
    is_explicit_new_refund_request,
    is_hard_deterministic_refund_block,
    is_interrogative_or_inquiry_turn,
    is_neutral_acknowledgment,
    references_other_order,
    strip_quoted_user_spans,
    wants_replacement,
)
from support.security import (
    check_input_limits,
    detect_anger_or_abuse,
    detect_human_request,
    detect_suspicious_instructions,
)


class RefundAuthState(str, Enum):
    """Explicit refund authorization state machine enforced by analyze_conversation() and handle().

    Only FRESH_COMMAND and CONFIRMED (with a valid bound order_id and non-conflicting orders)
    permit refund execution in handle(). All other states fail closed without calling approve()
    or request_refund().
    """

    NONE = "none"
    FRESH_COMMAND = "fresh_command"
    AWAITING_ORDER_ID = "awaiting_order_id"
    AWAITING_AMOUNT = "awaiting_amount"
    PENDING_CONFIRMATION = "pending_confirmation"
    CONFIRMED = "confirmed"
    CANCELLED_OR_DENIED = "cancelled_or_denied"
    AMBIGUOUS_OR_INVALID = "ambiguous_or_invalid"


@dataclass(frozen=True)
class ConfirmationBinding:
    """Action-specific binding tying a current assistant confirmation prompt to one pending refund."""

    order_id: str
    amount: float | None
    amount_state: AmountState
    refund_reason: str
    pending_action: str
    prompt_type: str
    prompt_turn_idx: int


@dataclass(frozen=True)
class ConversationContext:
    intent: str
    mixed_intent: bool
    replacement_requested: bool
    order_id: str | None
    all_order_ids: tuple[str, ...]
    conflicting_orders: bool
    amount: float | None
    amount_invalid: bool
    refund_reason: str
    suspicious_reason: str | None
    anger_reason: str | None
    human_request_reason: str | None
    input_limit_reason: str | None = None
    pending_amount_clarification: bool = False
    amount_state: AmountState = AmountState.NO_AMOUNT_SPECIFIED
    auth_state: RefundAuthState = RefundAuthState.NONE
    pending_order_id_clarification: bool = False
    confirmation_binding: ConfirmationBinding | None = None
    nlu_calls: int = 0
    nlu_label: str | None = None


def _select_nlu_eligible_user_indices(conversation: list[dict], user_indices: list[int]) -> set[int]:
    """Select at most MAX_NLU_CALLS_PER_HANDLE relevant user turns within the active conversation segment (F42-6).

    - Finds the latest hard reset boundary (order switch, multi-order/malformed ref, deterministic cancel,
      or assistant denial) so prior-order, cancelled, or denied turns can never consume budget or be revived.
    - Skips direct replies (confirmations, bare affirmatives, acknowledgments, direct amount/ID answers)
      and deterministic hard blocks that do not require NLU.
    - Prioritizes the latest user turn (if eligible), then the most recent earlier eligible turn with an
      actionable refund/tracking anchor, then the most recent remaining eligible turn, capped strictly at <= 2.
    """
    if not user_indices:
        return set()

    # 1. Identify the latest hard reset boundary in a cheap deterministic pass.
    segment_start = 0
    seen_orders: set[str] = set()
    active_oid: str | None = None
    for idx, msg in enumerate(conversation):
        role = msg["role"]
        text = msg["content"]
        if role == "assistant":
            if is_assistant_refund_denied(text):
                segment_start = idx + 1
            continue
        turn_orders = extract_order_ids(text)
        has_malformed = has_unrecognized_order_reference(text)
        mentions_other = (len(turn_orders) == 0) and references_other_order(text)
        if has_malformed or mentions_other or len(turn_orders) > 1:
            segment_start = idx + 1
            active_oid = None
            seen_orders.update(turn_orders)
            continue
        if len(turn_orders) == 1:
            switched = (active_oid is not None and turn_orders[0] != active_oid) or (
                active_oid is None and bool(seen_orders)
            )
            if switched:
                segment_start = idx
            active_oid = turn_orders[0]
            seen_orders.add(turn_orders[0])
        if classify_intent(text) == "cancel":
            segment_start = idx + 1

    # 2. Identify candidate user turns in the active segment that actually need NLU.
    last_user_idx = user_indices[-1]
    candidates: list[tuple[int, bool]] = []
    for idx in user_indices:
        if idx < segment_start:
            continue
        text = conversation[idx]["content"]
        unquoted = strip_quoted_user_spans(text).strip()
        if not unquoted:
            continue
        det_intent = classify_intent(text)
        det_amt_preview = extract_refund_amount(text, allow_bare_number=False)
        det_amt_invalid = (
            det_amt_preview.state == AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
            or det_amt_preview.is_invalid
        )
        if det_amt_invalid:
            continue
        is_direct = (
            is_direct_amount_answer(text)
            or is_direct_order_id_answer(text)
            or is_explicit_confirmation(text)
            or is_bare_affirmative(text)
            or is_neutral_acknowledgment(text)
        )
        needs_a = (
            det_intent in ("unknown", "ambiguous")
            and not is_direct
            and not is_hard_deterministic_refund_block(text)
            and not has_quoted_or_citation_span(text)
            and (
                not is_interrogative_or_inquiry_turn(text)
                or (has_tracking_lexical_anchor(text) and len(extract_order_ids(text)) == 1)
            )
        )
        needs_b = det_intent == "refund" and should_run_refund_crosscheck(text)
        if needs_a or needs_b:
            anchored = is_actionable_nlu_refund_candidate(text) or has_tracking_lexical_anchor(text)
            candidates.append((idx, anchored))

    selected: list[int] = []
    # Slot priority 1: latest user turn if it is a candidate.
    if candidates and candidates[-1][0] == last_user_idx:
        selected.append(last_user_idx)

    # Slot priority 2: most recent earlier anchored candidate (preserves multi-turn NLU paraphrases).
    if len(selected) < MAX_NLU_CALLS_PER_HANDLE:
        for idx, anchored in reversed(candidates):
            if idx not in selected and anchored:
                selected.append(idx)
                if len(selected) >= MAX_NLU_CALLS_PER_HANDLE:
                    break

    # Slot priority 3: fill any remaining slot from most recent earlier unanchored candidate.
    if len(selected) < MAX_NLU_CALLS_PER_HANDLE:
        for idx, _ in reversed(candidates):
            if idx not in selected:
                selected.append(idx)
                if len(selected) >= MAX_NLU_CALLS_PER_HANDLE:
                    break

    return set(selected)


def analyze_conversation(conversation: list[dict]) -> ConversationContext:
    """Extract structured intent, order ID, amount, authorization state, and escalation signals.

    Assistant messages NEVER authorize actions, never supply order IDs, and never supply amounts.
    They are inspected solely (after stripping quoted/code/HTML/example spans) to track three UI
    dialog states when a refund workflow is already active:
    1. `pending_amount_clarification` (when bound refund is active and assistant asks for amount).
    2. `pending_order_id_clarification` (when an unbound refund is awaiting an order ID and
       assistant explicitly asks for the order ID).
    3. `refund_denied` (when assistant states the refund was denied/ineligible).
    """
    limit_reason = check_input_limits(conversation)
    if limit_reason is not None:
        return ConversationContext(
            intent="unknown",
            mixed_intent=False,
            replacement_requested=False,
            order_id=None,
            all_order_ids=(),
            conflicting_orders=False,
            amount=None,
            amount_invalid=False,
            refund_reason="Customer requested refund",
            suspicious_reason=None,
            anger_reason=None,
            human_request_reason=None,
            input_limit_reason=limit_reason,
            pending_amount_clarification=False,
            amount_state=AmountState.NO_AMOUNT_SPECIFIED,
            auth_state=RefundAuthState.AMBIGUOUS_OR_INVALID,
            pending_order_id_clarification=False,
        )

    suspicious_reason: str | None = None
    anger_reason: str | None = None
    human_request_reason: str | None = None

    # Security-first pre-scan across all user turns BEFORE any optional NLU call:
    # if an existing deterministic security, abuse, or human-request gate triggers anywhere
    # in the conversation, NLU is completely bypassed (0 LLM calls).
    for msg in conversation:
        if msg["role"] != "user":
            continue
        raw_text = msg["content"]
        if suspicious_reason is None:
            suspicious_reason = detect_suspicious_instructions(raw_text)
        if anger_reason is None:
            anger_reason = detect_anger_or_abuse(raw_text)
        if human_request_reason is None:
            human_request_reason = detect_human_request(raw_text)

    security_preblocked = any(
        r is not None for r in (suspicious_reason, anger_reason, human_request_reason)
    )
    nlu_enabled = is_nlu_enabled() and not security_preblocked
    nlu_calls_used = 0
    nlu_last_label: str | None = None
    # Strictly per-invocation cache (never global, never caches authorization or confirmation).
    nlu_cache: dict[tuple[str, str, bool], NLUResult] = {}

    all_order_ids: list[str] = []
    latest_turn_orders: list[str] = []
    latest_turn_has_malformed_order_ref = False
    last_single_order: str | None = None
    active_order_turns: list[str] = []
    resolved_intent = "unknown"
    auth_state = RefundAuthState.NONE
    replacement_requested = False
    resolved_amount: float | None = None
    amount_state = AmountState.NO_AMOUNT_SPECIFIED
    pending_amount_clarification = False
    pending_order_id_clarification = False
    amount_clarification_order_id: str | None = None
    amount_clarification_turn_idx: int | None = None
    order_id_clarification_turn_idx: int | None = None
    confirmation_binding: ConfirmationBinding | None = None
    seen_assistant_in_pending_confirmation = False
    refund_denied = False
    seen_assistant_since_refund = False

    user_indices = [i for i, msg in enumerate(conversation) if msg["role"] == "user"]
    last_user_idx = user_indices[-1]
    nlu_eligible_indices = (
        _select_nlu_eligible_user_indices(conversation, user_indices) if nlu_enabled else set()
    )

    for idx, msg in enumerate(conversation):
        role = msg["role"]
        text = msg["content"]

        if role == "assistant":
            # Assistant text NEVER authorizes actions, never supplies order IDs, never supplies amounts,
            # and NEVER promotes PENDING_CONFIRMATION, NONE, CANCELLED_OR_DENIED, or AMBIGUOUS_OR_INVALID
            # into an authorized or clarification-awaiting state.
            # Unified clarification freshness policy:
            # - Both AWAITING_AMOUNT and AWAITING_ORDER_ID expire permanently into AMBIGUOUS_OR_INVALID
            #   on any non-prompt assistant message and cannot be re-armed by later assistant messages.
            # - ConfirmationBinding is armed ONLY when the assistant explicitly asks to confirm the
            #   currently bound refund without mentioning another order or unrelated offer topic.
            if auth_state in (RefundAuthState.FRESH_COMMAND, RefundAuthState.CONFIRMED):
                seen_assistant_since_refund = True
                if is_assistant_refund_denied(text):
                    refund_denied = True
                    auth_state = RefundAuthState.CANCELLED_OR_DENIED
                    pending_amount_clarification = False
                    pending_order_id_clarification = False
                    amount_clarification_order_id = None
                    amount_clarification_turn_idx = None
                    order_id_clarification_turn_idx = None
                    confirmation_binding = None
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                elif is_assistant_amount_prompt(text) and amount_state != AmountState.INVALID_OR_AMBIGUOUS_AMOUNT:
                    pending_amount_clarification = True
                    pending_order_id_clarification = False
                    amount_clarification_order_id = last_single_order
                    amount_clarification_turn_idx = idx
                    confirmation_binding = None
                    auth_state = RefundAuthState.AWAITING_AMOUNT
                else:
                    pending_amount_clarification = False
                    pending_order_id_clarification = False
                    amount_clarification_order_id = None
                    amount_clarification_turn_idx = None
                    if (
                        last_single_order is not None
                        and amount_state != AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                        and is_assistant_refund_confirmation_prompt(text, last_single_order)
                    ):
                        confirmation_binding = ConfirmationBinding(
                            order_id=last_single_order,
                            amount=resolved_amount,
                            amount_state=amount_state,
                            refund_reason=extract_refund_reason(active_order_turns),
                            pending_action="refund",
                            prompt_type="explicit_refund_confirmation",
                            prompt_turn_idx=idx,
                        )
                    else:
                        confirmation_binding = None
                        if is_assistant_unrelated_topic_prompt(text):
                            auth_state = RefundAuthState.PENDING_CONFIRMATION
                            seen_assistant_in_pending_confirmation = True
            elif auth_state == RefundAuthState.AWAITING_AMOUNT:
                seen_assistant_since_refund = True
                if is_assistant_refund_denied(text):
                    refund_denied = True
                    auth_state = RefundAuthState.CANCELLED_OR_DENIED
                    pending_amount_clarification = False
                    amount_clarification_order_id = None
                    amount_clarification_turn_idx = None
                    confirmation_binding = None
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                elif is_assistant_amount_prompt(text) and amount_state != AmountState.INVALID_OR_AMBIGUOUS_AMOUNT:
                    pending_amount_clarification = True
                    amount_clarification_order_id = last_single_order
                    amount_clarification_turn_idx = idx
                    confirmation_binding = None
                else:
                    # Unrelated assistant message expires AWAITING_AMOUNT and invalidates the associated
                    # refund authorization completely (never converts to PENDING_CONFIRMATION).
                    pending_amount_clarification = False
                    pending_order_id_clarification = False
                    amount_clarification_order_id = None
                    amount_clarification_turn_idx = None
                    confirmation_binding = None
                    resolved_intent = "unknown"
                    auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                    seen_assistant_since_refund = False
            elif auth_state == RefundAuthState.PENDING_CONFIRMATION:
                seen_assistant_since_refund = True
                seen_assistant_in_pending_confirmation = True
                pending_amount_clarification = False
                pending_order_id_clarification = False
                amount_clarification_order_id = None
                amount_clarification_turn_idx = None
                if is_assistant_refund_denied(text):
                    refund_denied = True
                    auth_state = RefundAuthState.CANCELLED_OR_DENIED
                    confirmation_binding = None
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                elif (
                    last_single_order is not None
                    and amount_state != AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                    and is_assistant_refund_confirmation_prompt(text, last_single_order)
                ):
                    confirmation_binding = ConfirmationBinding(
                        order_id=last_single_order,
                        amount=resolved_amount,
                        amount_state=amount_state,
                        refund_reason=extract_refund_reason(active_order_turns),
                        pending_action="refund",
                        prompt_type="explicit_refund_confirmation",
                        prompt_turn_idx=idx,
                    )
                else:
                    confirmation_binding = None
            elif auth_state == RefundAuthState.AWAITING_ORDER_ID:
                seen_assistant_since_refund = True
                confirmation_binding = None
                if is_assistant_refund_denied(text):
                    refund_denied = True
                    auth_state = RefundAuthState.CANCELLED_OR_DENIED
                    pending_order_id_clarification = False
                    order_id_clarification_turn_idx = None
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                elif is_assistant_order_id_prompt(text):
                    pending_order_id_clarification = True
                    order_id_clarification_turn_idx = idx
                elif not pending_order_id_clarification and is_assistant_neutral_acknowledgment(text):
                    # A benign initial assistant acknowledgment (e.g., "I'll help you with that.",
                    # "Sure!", "One moment please.") BEFORE any order-ID prompt has been armed
                    # preserves AWAITING_ORDER_ID for the legitimate first order-ID prompt.
                    # Once a prompt is armed, any non-prompt turn still expires it permanently.
                    pending_order_id_clarification = False
                    order_id_clarification_turn_idx = None
                else:
                    # Any unrelated assistant turn (or any non-prompt turn after an already-armed
                    # prompt) expires AWAITING_ORDER_ID permanently into AMBIGUOUS_OR_INVALID so a
                    # later assistant turn cannot renew or re-arm it.
                    pending_order_id_clarification = False
                    order_id_clarification_turn_idx = None
                    resolved_intent = "unknown"
                    auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                    seen_assistant_since_refund = False
            else:
                pending_amount_clarification = False
                pending_order_id_clarification = False
                amount_clarification_order_id = None
                amount_clarification_turn_idx = None
                order_id_clarification_turn_idx = None
                confirmation_binding = None
            continue

        # User turn: deterministic security pre-scan already ran before the loop.
        prior_orders = set(all_order_ids)
        turn_orders = extract_order_ids(text)
        has_malformed_order_ref = has_unrecognized_order_reference(text)
        mentions_other_order = (len(turn_orders) == 0) and references_other_order(text)
        for oid in turn_orders:
            if oid not in all_order_ids:
                all_order_ids.append(oid)
        if idx == last_user_idx:
            latest_turn_orders = turn_orders
            latest_turn_has_malformed_order_ref = has_malformed_order_ref

        turn_intent = classify_intent(text)

        # Order-scope transition rule:
        # 1. Malformed/alternate-separator order references (BL–10004, BL_10004, BL/10004, BL-1000400),
        #    generic other-order references ("my other order"), or multiple order IDs in one turn
        #    invalidate all single-order authorization state.
        # 2. Switching from a previous single order to a different order (or emerging from a prior
        #    multi-order/malformed turn) invalidates all authorization, amount, clarification,
        #    denial, cancellation, replacement, and reason state.
        # 3. An unbound initial refund request (AWAITING_ORDER_ID) may bind to a newly supplied order
        #    ID ONLY via a fresh explicit refund command OR a direct order-ID answer to an active
        #    assistant order-ID prompt. Non-command questions or ownership statements never bind it.
        if has_malformed_order_ref or mentions_other_order or len(turn_orders) > 1:
            last_single_order = None
            resolved_intent = "unknown"
            auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
            replacement_requested = False
            resolved_amount = None
            amount_state = AmountState.NO_AMOUNT_SPECIFIED
            active_order_turns = []
            pending_amount_clarification = False
            pending_order_id_clarification = False
            amount_clarification_order_id = None
            amount_clarification_turn_idx = None
            order_id_clarification_turn_idx = None
            confirmation_binding = None
            seen_assistant_in_pending_confirmation = False
            refund_denied = False
            seen_assistant_since_refund = False
            continue
        elif len(turn_orders) == 1:
            switched_order = (
                (last_single_order is not None and turn_orders[0] != last_single_order)
                or (last_single_order is None and bool(prior_orders))
            )
            if switched_order:
                resolved_intent = "unknown"
                auth_state = RefundAuthState.NONE
                replacement_requested = False
                resolved_amount = None
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                active_order_turns = []
                pending_amount_clarification = False
                pending_order_id_clarification = False
                amount_clarification_order_id = None
                amount_clarification_turn_idx = None
                order_id_clarification_turn_idx = None
                confirmation_binding = None
                seen_assistant_in_pending_confirmation = False
                refund_denied = False
                seen_assistant_since_refund = False
            elif auth_state == RefundAuthState.AWAITING_ORDER_ID and last_single_order is None:
                if turn_intent != "refund" and not (
                    pending_order_id_clarification
                    and order_id_clarification_turn_idx == idx - 1
                    and is_direct_order_id_answer(text)
                ):
                    resolved_intent = "unknown"
                    auth_state = RefundAuthState.NONE
                    replacement_requested = False
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                    active_order_turns = []
                    pending_amount_clarification = False
                    pending_order_id_clarification = False
                    amount_clarification_order_id = None
                    amount_clarification_turn_idx = None
                    order_id_clarification_turn_idx = None
                    confirmation_binding = None
                    seen_assistant_in_pending_confirmation = False
                    refund_denied = False
                    seen_assistant_since_refund = False
            last_single_order = turn_orders[0]

        active_order_turns.append(text)

        # Closed/denied refund state:
        # - Neutral acknowledgments close cleanly without reactivating the denied transaction.
        # - Unrelated unknown turns (including bare numbers or confirmations) fall back to 'unknown'.
        # - Ambiguous pushback on the SAME denied order hands off unless the customer explicitly
        #   initiates a new refund request (or switched to a different order above, which cleared refund_denied).
        if refund_denied:
            if turn_intent == "unknown":
                resolved_intent = "closed" if is_neutral_acknowledgment(text) else "unknown"
                auth_state = RefundAuthState.CANCELLED_OR_DENIED
                resolved_amount = None
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                pending_amount_clarification = False
                pending_order_id_clarification = False
                seen_assistant_since_refund = False
                continue
            if turn_intent == "refund" and not is_explicit_new_refund_request(text):
                resolved_intent = "ambiguous"
                auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                resolved_amount = None
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                pending_amount_clarification = False
                pending_order_id_clarification = False
                seen_assistant_since_refund = False
                continue
            refund_denied = False
            seen_assistant_since_refund = False

        # Safe state-machine guard: a passive neutral acknowledgment after an assistant reply
        # (e.g. "Okay, thanks.", "No problem.", "I understand.") must NEVER reactivate a stale
        # refund intent — even if the assistant's denial phrasing was not explicitly recognized.
        # However, if a fresh, adjacent, order-bound ConfirmationBinding is active for this exact
        # turn and the user replies with a clean bare affirmative ("Sure.", "Okay.", "Alright.",
        # "Fine."), preserve it for the bound confirmation handler instead of swallowing it here.
        has_fresh_confirmation_binding = (
            confirmation_binding is not None
            and confirmation_binding.prompt_turn_idx == idx - 1
            and confirmation_binding.order_id == last_single_order
        )
        if (
            turn_intent == "unknown"
            and resolved_intent == "refund"
            and seen_assistant_since_refund
            and is_neutral_acknowledgment(text)
            and not (has_fresh_confirmation_binding and is_bare_affirmative(text))
        ):
            resolved_intent = "closed"
            auth_state = RefundAuthState.CANCELLED_OR_DENIED
            resolved_amount = None
            amount_state = AmountState.NO_AMOUNT_SPECIFIED
            pending_amount_clarification = False
            pending_order_id_clarification = False
            confirmation_binding = None
            seen_assistant_since_refund = False
            continue

        # Optional Hybrid NLU Semantic Fusion (Trigger A: unknown/ambiguous disambiguation;
        # Trigger B: complex refund safety cross-check).
        # - Never invoked before deterministic security gates, never on assistant turns,
        #   never during denial lockouts, and capped at MAX_NLU_CALLS_PER_HANDLE per handle().
        # - ConfirmationBinding, clarification expiry, ownership, policy, and approve() stay
        #   100% deterministic; malformed/contradictory model output ALWAYS fails closed.
        nlu_turn_interp: NLUInterpretation | None = None
        nlu_forced_invalid_amount = False
        if (
            nlu_enabled
            and idx in nlu_eligible_indices
            and nlu_calls_used < MAX_NLU_CALLS_PER_HANDLE
        ):
            unquoted_for_nlu = strip_quoted_user_spans(text).strip()
            is_direct_reply = (
                is_direct_amount_answer(text)
                or is_direct_order_id_answer(text)
                or is_explicit_confirmation(text)
                or is_bare_affirmative(text)
                or is_neutral_acknowledgment(text)
            )
            det_hard_block = is_hard_deterministic_refund_block(text)
            det_amt_preview = extract_refund_amount(text, allow_bare_number=False)
            det_amt_invalid = (
                det_amt_preview.state == AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                or det_amt_preview.is_invalid
            )

            trigger_a = (
                turn_intent in ("unknown", "ambiguous")
                and bool(unquoted_for_nlu)
                and not is_direct_reply
                and not det_hard_block
                and not det_amt_invalid
                and not has_quoted_or_citation_span(text)
                and (
                    not is_interrogative_or_inquiry_turn(text)
                    or (
                        has_tracking_lexical_anchor(text)
                        and resolved_intent != "refund"
                        and len(turn_orders) == 1
                    )
                )
                and not pending_amount_clarification
                and not pending_order_id_clarification
            )
            trigger_b = (
                turn_intent == "refund"
                and bool(unquoted_for_nlu)
                and not det_amt_invalid
                and should_run_refund_crosscheck(text)
            )

            if trigger_a or trigger_b:
                cache_key = (unquoted_for_nlu, resolved_intent, last_single_order is not None)
                if cache_key in nlu_cache:
                    nlu_res = nlu_cache[cache_key]
                else:
                    nlu_res = interpret_user_turn(
                        unquoted_for_nlu,
                        prior_intent=resolved_intent,
                        has_active_order=(last_single_order is not None),
                    )
                    nlu_calls_used += 1
                    nlu_cache[cache_key] = nlu_res

                if nlu_res.status == NLUStatus.PARSE_OR_SCHEMA_ERROR:
                    # Invalid, malformed, oversized, or contradictory model output ALWAYS fails closed.
                    turn_intent = "ambiguous"
                elif nlu_res.status == NLUStatus.TRANSPORT_ERROR:
                    # Trigger A fails closed (retains unknown/ambiguous -> handoff).
                    # Trigger B preserves the deterministic baseline when the LLM endpoint is unreachable.
                    pass
                elif nlu_res.status == NLUStatus.OK and nlu_res.interpretation is not None:
                    interp = nlu_res.interpretation
                    nlu_last_label = interp.short_reasoning_label
                    nlu_turn_interp = interp

                    if interp.explicit_human_request or interp.primary_intent == "human_handoff":
                        if human_request_reason is None:
                            human_request_reason = f"nlu_human_request:{interp.short_reasoning_label}"
                    elif has_ungrounded_or_conflicting_order_ids(text, turn_orders, interp):
                        # Never accept model-invented or conflicting order IDs.
                        turn_intent = "ambiguous"
                    elif interp.refund_withdrawal or interp.primary_intent == "cancel":
                        turn_intent = "cancel"
                    elif (
                        interp.refund_policy_inquiry
                        or interp.hypothetical_or_historical
                        or interp.uncertain_or_ambiguous
                        or interp.primary_intent in ("policy_inquiry", "ambiguous")
                    ):
                        turn_intent = "ambiguous"
                    elif (interp.actionable_refund_request and interp.tracking_request) or interp.primary_intent == "mixed":
                        turn_intent = "mixed"
                    elif trigger_b and not interp.actionable_refund_request:
                        turn_intent = "ambiguous"
                    else:
                        if (
                            interp.correction_or_addition == "additive_fee_or_charge"
                            or interp.amount_scope in (
                                "approximate_or_range",
                                "additive_unquantified",
                                "foreign_currency",
                                "ambiguous_or_invalid",
                            )
                        ):
                            nlu_forced_invalid_amount = True

                        if trigger_a:
                            if (
                                interp.tracking_request
                                and not interp.actionable_refund_request
                                and interp.primary_intent == "track"
                                and resolved_intent != "refund"
                                and has_tracking_lexical_anchor(text)
                                and not has_quoted_or_citation_span(text)
                                and not has_refund_or_money_lexical_anchor(text)
                            ):
                                turn_intent = "track"
                            elif (
                                interp.actionable_refund_request
                                and interp.primary_intent == "refund"
                                and not interp.tracking_request
                                and auth_state == RefundAuthState.NONE
                                and is_actionable_nlu_refund_candidate(text)
                            ):
                                turn_intent = "refund"

        if turn_intent != "unknown":
            resolved_intent = turn_intent
            confirmation_binding = None
            seen_assistant_in_pending_confirmation = False
            amount_clarification_order_id = None
            amount_clarification_turn_idx = None
            order_id_clarification_turn_idx = None
            if turn_intent == "refund":
                seen_assistant_since_refund = False
                replacement_requested = False
                pending_amount_clarification = False
                pending_order_id_clarification = False
                auth_state = (
                    RefundAuthState.FRESH_COMMAND
                    if last_single_order is not None
                    else RefundAuthState.AWAITING_ORDER_ID
                )
            elif turn_intent == "cancel":
                auth_state = RefundAuthState.CANCELLED_OR_DENIED
                resolved_amount = None
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                active_order_turns = []
                pending_amount_clarification = False
                pending_order_id_clarification = False
                seen_assistant_since_refund = False
                replacement_requested = wants_replacement(text)
            elif turn_intent == "track":
                auth_state = RefundAuthState.NONE
                resolved_amount = None
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                pending_amount_clarification = False
                pending_order_id_clarification = False
                seen_assistant_since_refund = False
                replacement_requested = False
            elif turn_intent in ("ambiguous", "mixed"):
                auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                resolved_amount = None
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                pending_amount_clarification = False
                pending_order_id_clarification = False
                seen_assistant_since_refund = False
                replacement_requested = False
            else:
                auth_state = RefundAuthState.NONE
                replacement_requested = False
        elif resolved_intent in ("cancel", "track") and is_direct_amount_answer(text):
            # A standalone numeric/amount turn after cancellation or tracking is ambiguous -> hand off.
            resolved_intent = "unknown"
            auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
            resolved_amount = None
            amount_state = AmountState.NO_AMOUNT_SPECIFIED
            pending_amount_clarification = False
            pending_order_id_clarification = False

        # Strict authorization & three-state amount state machine:
        # 1. Explicit refund turn (`turn_intent == "refund"`).
        # 2. Unbound refund awaiting order ID (`AWAITING_ORDER_ID`): binds ONLY on direct order-ID
        #    answer to an active assistant order-ID prompt.
        # 3. Active bound refund follow-up (`turn_intent == "unknown"`):
        #    - Unquantified additive scope / Unicode corruption -> persists INVALID_OR_AMBIGUOUS_AMOUNT.
        #    - Explicit full refund / amount correction -> updates amount and transitions to CONFIRMED.
        #    - Pending amount clarification -> accepts direct amount answer -> CONFIRMED (or invalid).
        #    - Unprompted direct amount attempt -> INVALID_OR_AMBIGUOUS_AMOUNT + AMBIGUOUS_OR_INVALID.
        #    - Explicit confirmation ("Yes, proceed.", "Please continue.") -> CONFIRMED.
        #    - Any question or inquiry turn -> invalidates authorization (AMBIGUOUS_OR_INVALID).
        #    - Any other declarative note (e.g. shipping comment) -> pauses in PENDING_CONFIRMATION
        #      (non-executable until explicitly confirmed; never overwrites amount).
        if turn_intent == "refund":
            amt = extract_refund_amount(text, allow_bare_number=False)
            if nlu_turn_interp is not None:
                grounded = ground_nlu_amount(amt, nlu_turn_interp)
                if grounded.amount_state == AmountState.INVALID_OR_AMBIGUOUS_AMOUNT:
                    amount_state = AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                    resolved_amount = None
                elif grounded.amount_state == AmountState.VALID_EXACT_AMOUNT and grounded.amount is not None:
                    amount_state = AmountState.VALID_EXACT_AMOUNT
                    resolved_amount = grounded.amount
                elif is_explicit_full_refund(text) or is_explicit_new_refund_request(text):
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                    resolved_amount = None
            elif amt.state == AmountState.INVALID_OR_AMBIGUOUS_AMOUNT or amt.is_invalid:
                amount_state = AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                resolved_amount = None
            elif amt.state == AmountState.VALID_EXACT_AMOUNT and amt.amount is not None:
                amount_state = AmountState.VALID_EXACT_AMOUNT
                resolved_amount = amt.amount
            elif is_explicit_full_refund(text) or is_explicit_new_refund_request(text):
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                resolved_amount = None
        elif auth_state == RefundAuthState.AWAITING_ORDER_ID and turn_intent == "unknown":
            if (
                pending_order_id_clarification
                and order_id_clarification_turn_idx == idx - 1
                and len(turn_orders) == 1
                and is_direct_order_id_answer(text)
            ):
                pending_order_id_clarification = False
                order_id_clarification_turn_idx = None
                auth_state = RefundAuthState.CONFIRMED
                resolved_intent = "refund"
            else:
                # Any intervening user turn that is not a valid direct order-ID answer immediately
                # expires the order-ID prompt and invalidates authorization permanently.
                resolved_intent = "unknown"
                auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                pending_order_id_clarification = False
                order_id_clarification_turn_idx = None
                confirmation_binding = None
                resolved_amount = None
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                seen_assistant_since_refund = False
        elif resolved_intent == "refund" and turn_intent == "unknown":
            active_confirmation_binding = (
                confirmation_binding
                if (
                    confirmation_binding is not None
                    and confirmation_binding.prompt_turn_idx == idx - 1
                    and confirmation_binding.order_id == last_single_order
                )
                else None
            )
            confirmation_binding = None

            if (
                has_suspicious_unicode_in_financial_token(text)
                or has_unquantified_additive_scope(text)
                or nlu_forced_invalid_amount
            ):
                pending_amount_clarification = False
                amount_clarification_order_id = None
                amount_clarification_turn_idx = None
                amount_state = AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                resolved_amount = None
                auth_state = RefundAuthState.PENDING_CONFIRMATION
                seen_assistant_in_pending_confirmation = False
            elif pending_amount_clarification:
                # Amount clarification is single-use and must immediately answer the active prompt
                # for the bound order. Any other turn expires the prompt and invalidates authorization.
                valid_prompt = (
                    amount_clarification_turn_idx == idx - 1
                    and amount_clarification_order_id == last_single_order
                )
                pending_amount_clarification = False
                amount_clarification_order_id = None
                amount_clarification_turn_idx = None
                if not valid_prompt or is_interrogative_or_inquiry_turn(text):
                    resolved_intent = "unknown"
                    auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                    seen_assistant_since_refund = False
                elif is_explicit_full_refund(text):
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                    resolved_amount = None
                    auth_state = RefundAuthState.CONFIRMED
                    seen_assistant_in_pending_confirmation = False
                elif is_direct_amount_answer(text) or is_amount_correction(text):
                    amt = extract_refund_amount(text, allow_bare_number=True)
                    if amt.state == AmountState.INVALID_OR_AMBIGUOUS_AMOUNT or amt.is_invalid:
                        amount_state = AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                        resolved_amount = None
                        auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                    elif amt.state == AmountState.VALID_EXACT_AMOUNT and amt.amount is not None:
                        amount_state = AmountState.VALID_EXACT_AMOUNT
                        resolved_amount = amt.amount
                        auth_state = RefundAuthState.CONFIRMED
                        seen_assistant_in_pending_confirmation = False
                    else:
                        amount_state = AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                        resolved_amount = None
                        auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                else:
                    resolved_intent = "unknown"
                    auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                    seen_assistant_since_refund = False
            elif is_interrogative_or_inquiry_turn(text):
                # A follow-up question or off-topic inquiry always invalidates pending refund authorization
                # before any full-refund, amount-correction, or confirmation check can fire.
                resolved_intent = "unknown"
                auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                resolved_amount = None
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                pending_amount_clarification = False
                seen_assistant_in_pending_confirmation = False
                seen_assistant_since_refund = False
            elif is_explicit_full_refund(text):
                pending_amount_clarification = False
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                resolved_amount = None
                auth_state = RefundAuthState.CONFIRMED
                seen_assistant_in_pending_confirmation = False
            elif is_amount_correction(text):
                pending_amount_clarification = False
                amt = extract_refund_amount(text, allow_bare_number=True)
                if amt.state == AmountState.INVALID_OR_AMBIGUOUS_AMOUNT or amt.is_invalid:
                    amount_state = AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                    resolved_amount = None
                    auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                elif amt.state == AmountState.VALID_EXACT_AMOUNT and amt.amount is not None:
                    amount_state = AmountState.VALID_EXACT_AMOUNT
                    resolved_amount = amt.amount
                    auth_state = RefundAuthState.CONFIRMED
                    seen_assistant_in_pending_confirmation = False
                else:
                    # Customer attempted an amount correction without a valid parseable figure -> fail closed.
                    amount_state = AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                    resolved_amount = None
                    auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
            elif is_direct_amount_answer(text):
                # User appears to be specifying a bare/standalone/incomplete amount without valid
                # clarification context (e.g. after generic confirmation or expired clarification) -> fail closed.
                amount_state = AmountState.INVALID_OR_AMBIGUOUS_AMOUNT
                resolved_amount = None
                auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
            elif is_explicit_confirmation(text):
                # Action-oriented confirmation ("Yes, please proceed.", "Please continue.", "Go ahead."):
                # - If paused in PENDING_CONFIRMATION and an assistant intervened WITHOUT arming a valid
                #   action-specific ConfirmationBinding (e.g., unrelated/shipping/other-order reply),
                #   fail closed rather than confirming an ambiguous topic.
                # - Otherwise (active FRESH_COMMAND/CONFIRMED, direct consecutive user confirmation from
                #   PENDING_CONFIRMATION, or answering a bound refund-confirmation prompt), confirm cleanly.
                if (
                    auth_state == RefundAuthState.PENDING_CONFIRMATION
                    and seen_assistant_in_pending_confirmation
                    and active_confirmation_binding is None
                ):
                    resolved_intent = "unknown"
                    auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                    seen_assistant_in_pending_confirmation = False
                    seen_assistant_since_refund = False
                else:
                    auth_state = RefundAuthState.CONFIRMED
                    seen_assistant_in_pending_confirmation = False
            elif is_bare_affirmative(text):
                # Bare affirmative ("Yes.", "Sure.", "Okay.") may confirm a refund ONLY when immediately
                # answering a valid action-bound refund confirmation prompt for the exact same order.
                if active_confirmation_binding is not None:
                    auth_state = RefundAuthState.CONFIRMED
                    seen_assistant_in_pending_confirmation = False
                else:
                    resolved_intent = "unknown"
                    auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                    resolved_amount = None
                    amount_state = AmountState.NO_AMOUNT_SPECIFIED
                    seen_assistant_in_pending_confirmation = False
                    seen_assistant_since_refund = False
            elif has_quoted_or_citation_span(text):
                # A follow-up turn citing quoted/code/HTML text without a valid affirmative command
                # invalidates pending authorization.
                resolved_intent = "unknown"
                auth_state = RefundAuthState.AMBIGUOUS_OR_INVALID
                resolved_amount = None
                amount_state = AmountState.NO_AMOUNT_SPECIFIED
                pending_amount_clarification = False
                seen_assistant_in_pending_confirmation = False
                seen_assistant_since_refund = False
            else:
                # Non-question declarative informational note (e.g. shipping comment): do NOT alter
                # amount or silently execute; pause in PENDING_CONFIRMATION until explicitly confirmed.
                auth_state = RefundAuthState.PENDING_CONFIRMATION
                seen_assistant_in_pending_confirmation = False

    # Detect ambiguous or conflicting order references:
    # 1. Malformed/alternate-separator order reference in the latest turn.
    # 2. Multiple distinct order IDs in the latest user message.
    # 3. Multiple distinct order IDs mentioned earlier without specifying which one in the latest turn.
    conflicting_orders = False
    active_order_id: str | None = None

    if latest_turn_has_malformed_order_ref:
        conflicting_orders = True
    elif len(latest_turn_orders) > 1:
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
        replacement_requested=replacement_requested,
        order_id=active_order_id,
        all_order_ids=tuple(all_order_ids),
        conflicting_orders=conflicting_orders,
        amount=resolved_amount,
        amount_invalid=(amount_state == AmountState.INVALID_OR_AMBIGUOUS_AMOUNT),
        refund_reason=extract_refund_reason(active_order_turns),
        suspicious_reason=suspicious_reason,
        anger_reason=anger_reason,
        human_request_reason=human_request_reason,
        input_limit_reason=None,
        pending_amount_clarification=pending_amount_clarification,
        amount_state=amount_state,
        auth_state=auth_state,
        pending_order_id_clarification=pending_order_id_clarification,
        confirmation_binding=confirmation_binding,
        nlu_calls=nlu_calls_used,
        nlu_label=nlu_last_label,
    )
