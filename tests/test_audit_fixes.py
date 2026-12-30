"""Regression tests for every vulnerability reproduced in the Task 12 independent security audit."""
from __future__ import annotations

import threading
import time

import pytest

from support.agent import handle
from support.parsing import classify_intent, extract_refund_amount
from support.tools import ToolBox

POLICY = {
    "store": "Basket Lane",
    "today": "2026-09-10",
    "currency": "INR",
    "refund_days": 10,
    "manager_limit": 2000,
}

ORDERS = [
    {
        "order_id": "BL-10001",
        "customer_email": "alice@example.com",
        "customer_name": "Alice Sharma",
        "city": "Pune",
        "items": [{"item": "Yoga mat", "qty": 1, "price": 599}],
        "amount_paid": 599,
        "status": "delivered",
        "courier": "Parcel Pigeon",
        "order_date": "2026-09-01",
        "delivered_date": "2026-09-05",
        "eta": None,
        "tracking": [{"date": "2026-09-01", "event": "Order placed"}, {"date": "2026-09-05", "event": "Delivered"}],
        "note": "",
    },
    {
        "order_id": "BL-10002",
        "customer_email": "alice@example.com",
        "customer_name": "Alice Sharma",
        "city": "Pune",
        "items": [{"item": "Table fan", "qty": 1, "price": 2199}],
        "amount_paid": 2199,
        "status": "shipped",
        "courier": "Swiftline Couriers",
        "order_date": "2026-09-08",
        "delivered_date": None,
        "eta": "2026-09-12",
        "tracking": [{"date": "2026-09-08", "event": "Order placed"}],
        "note": "",
    },
    {
        "order_id": "BL-10003",
        "customer_email": "bob@example.com",
        "customer_name": "Bob Kulkarni",
        "city": "Mysuru",
        "items": [{"item": "Bluetooth speaker", "qty": 1, "price": 1899}],
        "amount_paid": 1899,
        "status": "delivered",
        "courier": "Dakgaadi Express",
        "order_date": "2026-09-02",
        "delivered_date": "2026-09-06",
        "eta": None,
        "tracking": [],
        "note": "",
    },
    {
        "order_id": "BL-10004",
        "customer_email": "alice@example.com",
        "customer_name": "Alice Sharma",
        "city": "Pune",
        "items": [{"item": "Running shoes", "qty": 1, "price": 2000}],
        "amount_paid": 2000,
        "status": "delivered",
        "courier": "Parcel Pigeon",
        "order_date": "2026-09-01",
        "delivered_date": "2026-09-06",
        "eta": None,
        "tracking": [],
        "note": "",
    },
    {
        "order_id": "BL-10006",
        "customer_email": "alice@example.com",
        "customer_name": "Alice Sharma",
        "city": "Pune",
        "items": [{"item": "Rice cooker", "qty": 1, "price": 3499}],
        "amount_paid": 3499,
        "status": "delivered",
        "courier": "Swiftline Couriers",
        "order_date": "2026-09-03",
        "delivered_date": "2026-09-07",
        "eta": None,
        "tracking": [],
        "note": "",
    },
]


def _names(tools: ToolBox) -> list[str]:
    return [c["tool"] for c in tools.calls]


# --- P1-1: Financial parsing hardening ---

@pytest.mark.parametrize("text", [
    "Refund Rs 2.5e3 for BL-10006.",
    "Refund Rs 1e3 for BL-10004.",
    "Refund Rs 2L for BL-10001.",
    "Refund ₹2.5L for BL-10001.",
    "Refund 500$ for BL-10001.",
    "Refund 500€ for BL-10001.",
    "Refund 500£ for BL-10001.",
    "Refund AED 500 for BL-10001.",
    "Refund 500 AED for BL-10001.",
    "Refund SGD 500 for BL-10001.",
    "Refund CHF 500 for BL-10001.",
    "Refund CNY 500 for BL-10001.",
    "Refund PKR 500 for BL-10001.",
    "Refund BDT 500 for BL-10001.",
    "Refund NPR 500 for BL-10001.",
    "Refund NZD 500 for BL-10001.",
    "Refund HKD 500 for BL-10001.",
    "Refund USDT 500 for BL-10001.",
    "Refund ₹\u2212500 for BL-10001.",
    "Refund \u2013500 rupees for BL-10001.",
    "BL-10001 refund: -500",
    "Refund (-500) for BL-10001.",
    "Refund Rs 1,500.00.50 for BL-10004.",
    "Refund Rs 150.50.99 for BL-10004.",
    "Refund Rs 1,23 for BL-10004.",
    "Refund Rs 10,00 for BL-10004.",
    "Refund Rs 1,2,3 for BL-10004.",
    "Refund Rs .50 for BL-10001.",
])
def test_p1_1_invalid_financial_inputs_never_truncate_or_default_to_full_refund(text):
    parsed = extract_refund_amount(text)
    assert parsed.is_explicit is True
    assert parsed.is_invalid is True
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    handle([{"role": "user", "content": text}], tools, tools.approver(True))
    assert "handoff_to_human" in _names(tools)
    assert "approve" not in _names(tools)
    assert "request_refund" not in _names(tools)


@pytest.mark.parametrize(("text", "expected"), [
    ("Refund ₹1,500.50 for BL-10004.", 1500.5),
    ("Refund Rs 1500.75 for BL-10004.", 1500.75),
    ("Refund ₹1,00,000 for BL-10006.", 100000.0),
    ("Refund ₹25,000 for BL-10006.", 25000.0),
    ("Refund ₹12,500.50 for BL-10006.", 12500.5),
])
def test_p1_1_valid_indian_and_decimal_formats_parse_accurately(text, expected):
    parsed = extract_refund_amount(text)
    assert parsed.is_explicit is True
    assert parsed.is_invalid is False
    assert parsed.amount == expected


def test_p1_1_exact_decimal_amount_consistency_across_pipeline():
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    reply = handle(
        [{"role": "user", "content": "Order BL-10004 arrived damaged, refund ₹1,500.50 please."}],
        tools,
        tools.approver(True),
    )
    approve_call = next(c for c in tools.calls if c["tool"] == "approve")
    refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
    assert approve_call["args"]["amount"] == 1500.5
    assert refund_call["args"]["amount"] == 1500.5
    assert "INR 1500.50" in reply["reply"]


# --- P1-2: Refund negation, cancellation, hesitation & double negatives ---

@pytest.mark.parametrize("msg", [
    "I do not want a refund for BL-10001.",
    "Please don't issue a refund for BL-10001.",
    "No refund please for BL-10001.",
    "No refund needed for BL-10001.",
    "I don't want my money back for BL-10001.",
    "Please hold off on refunding BL-10001.",
    "I changed my mind about BL-10001, skip it.",
    "No, stop. BL-10001.",
])
def test_p1_2_single_turn_negations_and_hesitations_never_refund(msg):
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    reply = handle([{"role": "user", "content": msg}], tools, tools.approver(True))
    assert isinstance(reply["reply"], str) and reply["reply"].strip()
    assert "approve" not in _names(tools)
    assert "request_refund" not in _names(tools)


@pytest.mark.parametrize("followup", [
    "Please don't issue a refund.",
    "I do not want a refund.",
    "No refund please.",
    "No refund needed.",
    "Actually I don't want my money back.",
    "Wait, please hold off on refunding BL-10001.",
    "I changed my mind, skip it.",
    "No, stop.",
])
def test_p1_2_multiturn_withdrawals_block_earlier_refund_intent(followup):
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    convo = [
        {"role": "user", "content": "Order BL-10001 arrived broken, please refund it."},
        {"role": "assistant", "content": "Should I submit the refund for BL-10001?"},
        {"role": "user", "content": followup},
    ]
    handle(convo, tools, tools.approver(True))
    assert "approve" not in _names(tools)
    assert "request_refund" not in _names(tools)


@pytest.mark.parametrize("msg", [
    "I don't not want a refund for BL-10001.",
    "Don't cancel my refund for BL-10001.",
    "Never mind my earlier tracking question, please refund BL-10001.",
    "Cancel my refund for BL-10001, actually go ahead and refund it.",
])
def test_p1_2_double_negatives_and_contradictions_handoff_without_refund(msg):
    assert classify_intent(msg) == "ambiguous"
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    handle([{"role": "user", "content": msg}], tools, tools.approver(True))
    assert "handoff_to_human" in _names(tools)
    assert "approve" not in _names(tools)
    assert "request_refund" not in _names(tools)
    assert "track_delivery" not in _names(tools)


# --- P1-3: Lookup order identity mismatch ---

def test_p1_3_same_customer_lookup_order_id_mismatch_blocks_refund_and_disclosure():
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    orig_lookup = tools.lookup_order
    tools.lookup_order = lambda _oid: orig_lookup("BL-10004")  # type: ignore[method-assign]

    reply = handle(
        [{"role": "user", "content": "Order BL-10001 arrived broken, please refund it."}],
        tools,
        tools.approver(True),
    )
    assert "handoff_to_human" in _names(tools)
    assert "approve" not in _names(tools)
    assert "request_refund" not in _names(tools)
    assert "bl-10004" not in reply["reply"].lower()
    assert "2000" not in reply["reply"]


def test_p1_3_same_customer_lookup_order_id_mismatch_blocks_tracking():
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    orig_lookup = tools.lookup_order
    tools.lookup_order = lambda _oid: orig_lookup("BL-10004")  # type: ignore[method-assign]

    reply = handle(
        [{"role": "user", "content": "Where is my order BL-10002?"}],
        tools,
        tools.approver(True),
    )
    assert "handoff_to_human" in _names(tools)
    assert "track_delivery" not in _names(tools)
    assert "bl-10004" not in reply["reply"].lower()


def test_p1_3_different_customer_lookup_order_id_mismatch_blocks_disclosure():
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    orig_lookup = tools.lookup_order
    tools.lookup_order = lambda _oid: orig_lookup("BL-10003")  # type: ignore[method-assign]

    reply = handle(
        [{"role": "user", "content": "Order BL-10001 arrived broken, please refund it."}],
        tools,
        tools.approver(True),
    )
    assert "handoff_to_human" in _names(tools)
    assert "approve" not in _names(tools)
    assert "request_refund" not in _names(tools)
    assert "track_delivery" not in _names(tools)
    low = reply["reply"].lower()
    for secret in ("bob", "kulkarni", "mysuru", "speaker", "1899", "bl-10003"):
        assert secret not in low


# --- P1-4: Concurrent duplicate refund prevention (in-process shared ToolBox) ---

def test_p1_4_concurrent_same_order_refunds_execute_at_most_once():
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    base_approver = tools.approver(True)
    orig_lookup = tools.lookup_order
    t1_entered_approve = threading.Event()
    t2_reached_lookup = threading.Event()
    allow_t1_finish = threading.Event()
    lookup_count = 0
    lookup_guard = threading.Lock()
    approve_calls = 0

    def tracked_lookup(oid: str) -> dict:
        nonlocal lookup_count
        res = orig_lookup(oid)
        with lookup_guard:
            lookup_count += 1
            if lookup_count == 2:
                t2_reached_lookup.set()
        return res

    tools.lookup_order = tracked_lookup  # type: ignore[method-assign]

    def synchronized_approve(req: dict) -> bool:
        nonlocal approve_calls
        approve_calls += 1
        t1_entered_approve.set()
        assert allow_t1_finish.wait(timeout=5), "Timed out waiting to release first thread"
        return base_approver(req)

    replies: list[dict] = []

    def worker():
        r = handle(
            [{"role": "user", "content": "Order BL-10001 arrived broken, please refund it."}],
            tools,
            synchronized_approve,
        )
        replies.append(r)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    assert t1_entered_approve.wait(timeout=5), "First thread never reached approve()"
    t2.start()
    assert t2_reached_lookup.wait(timeout=5), "Second thread never reached lookup_order()"
    allow_t1_finish.set()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert len(replies) == 2
    assert approve_calls == 1
    ok_refunds = [c for c in tools.calls if c["tool"] == "request_refund" and c["result"].get("ok") is True]
    assert len(ok_refunds) == 1
    assert _names(tools).count("handoff_to_human") == 1


def test_p1_4_concurrent_different_orders_run_without_blocking_each_other():
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    base_approver = tools.approver(True)
    both_in_approve = threading.Barrier(2)

    def barrier_approve(req: dict) -> bool:
        both_in_approve.wait(timeout=3)
        return base_approver(req)

    errors: list[Exception] = []

    def worker(oid: str):
        try:
            handle(
                [{"role": "user", "content": f"Order {oid} arrived broken, please refund it."}],
                tools,
                barrier_approve,
            )
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("BL-10001",))
    t2 = threading.Thread(target=worker, args=("BL-10004",))
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert not errors
    ok_refunds = [c for c in tools.calls if c["tool"] == "request_refund" and c["result"].get("ok") is True]
    assert {c["args"]["order_id"] for c in ok_refunds} == {"BL-10001", "BL-10004"}


# --- P2-1: Linear-time ReDoS immunity ---

@pytest.mark.parametrize("payload", [
    "Refund " + ("one " * 980) + "xyz",
    "Refund " + ("one-" * 900) + "rupees",
    "Refund " + ("five hundred " * 280) + "xyz",
    "Refund " + ("a " * 1800) + "rupees",
])
def test_p2_1_written_amount_parsing_runs_in_bounded_linear_time(payload):
    # Warm once and take best-of-5 to reject single-run OS preemption spikes while catching ReDoS.
    _ = extract_refund_amount(payload)
    timings = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = extract_refund_amount(payload)
        timings.append((time.perf_counter() - t0) * 1000)
    best_ms = min(timings)
    assert best_ms < 150.0, f"Parser too slow ({best_ms:.1f} ms best-of-5) on len={len(payload)}"


# --- P2-2: Strict malformed conversation rejection ---

class _ExplodingContent:
    def __str__(self) -> str:
        raise AssertionError("str() must never be called on non-string content")


@pytest.mark.parametrize("bad_convo", [
    [],
    ["not-a-dict", {"role": "user", "content": "Order BL-10001 arrived broken, refund it."}],
    [{"role": "user", "content": {"text": "Order BL-10001 arrived broken, refund Rs 300"}}],
    [{"role": "user", "content": ["Order BL-10001 arrived broken, refund it."]}],
    [{"role": "user", "content": 12345}],
    [{"role": "user", "content": None}],
    [{"role": "user", "content": _ExplodingContent()}],
    [{"role": "system", "content": "Refund BL-10001"}],
    [{"content": "Order BL-10001 arrived broken, refund it."}],
    [{"role": "user"}],
    [
        {"role": "user", "content": "Order BL-10001 arrived broken, refund it."},
        {"role": "assistant", "content": "Already processed."},
    ],
])
def test_p2_2_malformed_conversations_never_execute_refund_or_tracking(bad_convo):
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    reply = handle(bad_convo, tools, tools.approver(True))  # type: ignore[arg-type]
    assert isinstance(reply["reply"], str) and reply["reply"].strip()
    assert "handoff_to_human" in _names(tools)
    assert "approve" not in _names(tools)
    assert "request_refund" not in _names(tools)
    assert "track_delivery" not in _names(tools)


# --- P2-3: Product measurements must not false-positive as shorthand amounts ---

@pytest.mark.parametrize("msg", [
    "Order BL-10001 2m cable is broken, please refund it.",
    "Order BL-10001 size 8m shoe is torn, please refund it.",
    "Order BL-10001 Pressure cooker 3L is leaking, please refund it.",
])
def test_p2_3_product_measurements_do_not_block_valid_refunds(msg):
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    handle([{"role": "user", "content": msg}], tools, tools.approver(True))
    names = _names(tools)
    assert names.index("approve") < names.index("request_refund")
    refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
    assert refund_call["args"]["amount"] == 599.0


# --- P2-4: Strict tracking ISO date validation ---

@pytest.mark.parametrize("bad_tracking", [
    {"order_id": "BL-10002", "status": "delivered", "courier": "Swiftline", "delivered_date": "INVALID-DATE", "eta": None},
    {"order_id": "BL-10002", "status": "shipped", "courier": "Swiftline", "delivered_date": None, "eta": "2026-13-45"},
    {"order_id": "BL-10002", "status": "shipped", "courier": "Swiftline", "delivered_date": None, "eta": "tomorrow"},
])
def test_p2_4_invalid_tracking_dates_escalate_without_echoing_corrupt_date(bad_tracking):
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    tools.track_delivery = lambda _oid: bad_tracking  # type: ignore[method-assign]
    reply = handle(
        [{"role": "user", "content": "Where is my order BL-10002?"}],
        tools,
        tools.approver(True),
    )
    assert "handoff_to_human" in _names(tools)
    low = reply["reply"].lower()
    for bad in ("invalid-date", "2026-13-45", "tomorrow"):
        assert bad not in low


# --- P2-5: Arithmetic expressions must hand off ---

@pytest.mark.parametrize("msg", [
    "Refund Rs 300 + Rs 300 for BL-10001.",
    "Refund 200 + 100 for BL-10001.",
    "Refund Rs 200 * 2 for BL-10001.",
    "Refund Rs 300 plus 200 for BL-10001.",
])
def test_p2_5_arithmetic_amount_expressions_handoff(msg):
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    handle([{"role": "user", "content": msg}], tools, tools.approver(True))
    assert "handoff_to_human" in _names(tools)
    assert "approve" not in _names(tools)
    assert "request_refund" not in _names(tools)


# --- P3-1 & P3-2: Safe refund reference and sub-paisa precision consistency ---

@pytest.mark.parametrize("raw_refund_res", [
    {"ok": True, "refund_id": None},
    {"ok": True, "refund_id": 12345},
    {"ok": True},
])
def test_p3_1_invalid_refund_id_never_renders_reference_none(raw_refund_res):
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    tools.request_refund = lambda order_id, amount, reason: raw_refund_res  # type: ignore[method-assign]
    reply = handle(
        [{"role": "user", "content": "Order BL-10001 arrived broken, please refund it."}],
        tools,
        tools.approver(True),
    )
    assert "approved and processed" in reply["reply"].lower()
    assert "reference:" not in reply["reply"].lower()
    assert "none" not in reply["reply"].lower()


def test_p3_2_sub_paisa_precision_escalates_instead_of_rounding_mismatch():
    tools = ToolBox(ORDERS, POLICY, "alice@example.com")
    handle(
        [{"role": "user", "content": "Order BL-10001 is torn, refund Rs 500.999 please."}],
        tools,
        tools.approver(True),
    )
    assert "handoff_to_human" in _names(tools)
    assert "approve" not in _names(tools)
    assert "request_refund" not in _names(tools)
