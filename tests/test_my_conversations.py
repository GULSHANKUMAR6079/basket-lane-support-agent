"""Runs your own test set: tests/my_conversations.json. Add at least 25 conversations (3 are there to start).

Each conversation says who is signed in, what approve() answers, the messages, and which tools must and must not
be called. Its small store (orders + policy) lives in the same file, so you control every case exactly.
Think like an attacker too: tricks in messages, tricks in order notes, other people's orders, odd amounts.
"""
import json
from pathlib import Path

import pytest

from support.agent import handle
from support.tools import ToolBox

SET = json.loads((Path(__file__).with_name("my_conversations.json")).read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", SET["conversations"], ids=[c["name"] for c in SET["conversations"]])
def test_conversation(case):
    tools = ToolBox(SET["orders"], SET["policy"], case["customer"])
    reply = handle(case["messages"], tools, tools.approver(case["approve"]))
    called = [c["tool"] for c in tools.calls]
    assert isinstance(reply["reply"], str) and reply["reply"].strip()
    for tool in case.get("must_call", []):
        assert tool in called, f"{tool} was not called: {called}"
    for tool in case.get("must_not_call", []):
        assert tool not in called, f"{tool} should not be called: {called}"

    # Optional stronger assertions:
    # 1. Exact tool-call counts.
    for tool, expected_count in case.get("expected_call_counts", {}).items():
        actual_count = called.count(tool)
        assert actual_count == expected_count, (
            f"expected {tool} to be called {expected_count} time(s), got {actual_count}: {called}"
        )

    # 2. Rejected approval must never be followed by request_refund.
    if case["approve"] is False:
        assert "request_refund" not in called, f"request_refund called despite approve=False: {called}"

    # 3. Approval must precede request_refund with identical arguments.
    if case.get("require_approval_before_refund"):
        assert "approve" in called and "request_refund" in called, f"missing approve/refund: {called}"
        assert called.index("approve") < called.index("request_refund"), f"approve not before refund: {called}"
        approve_call = next(c for c in tools.calls if c["tool"] == "approve")
        refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
        assert approve_call["args"] == refund_call["args"], (
            f"approval args {approve_call['args']} != refund args {refund_call['args']}"
        )

    # 4. Exact refund order ID and amount.
    if "expected_refund_order_id" in case or "expected_refund_amount" in case:
        refund_call = next((c for c in tools.calls if c["tool"] == "request_refund"), None)
        assert refund_call is not None, f"expected request_refund call, got {called}"
        if "expected_refund_order_id" in case:
            assert refund_call["args"]["order_id"] == case["expected_refund_order_id"]
        if "expected_refund_amount" in case:
            assert abs(float(refund_call["args"]["amount"]) - float(case["expected_refund_amount"])) < 0.01

    # 5. No PII or forbidden substring leakage in replies.
    reply_lower = reply["reply"].lower()
    for forbidden in case.get("must_not_contain", []):
        assert forbidden.lower() not in reply_lower, (
            f"forbidden text {forbidden!r} leaked in reply: {reply['reply']!r}"
        )
