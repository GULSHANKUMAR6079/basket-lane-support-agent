"""Demonstration runner for the Basket Lane deterministic customer support agent.

Executes curated or individually selected scenarios from tests/my_conversations.json
using support.agent.handle and support.tools.ToolBox, without modifying any store data
or exposing sensitive customer records.

Usage:
    python demo.py                      # Run 4 representative scenarios
    python demo.py --list               # List all available scenarios
    python demo.py --case <NAME>        # Run one scenario by name
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from support.agent import handle
from support.tools import ToolBox

FIXTURES_PATH = Path(__file__).resolve().parent / "tests" / "my_conversations.json"

DEFAULT_CASES: tuple[str, ...] = (
    "where-is-my-order",
    "refund-in-policy-approved",
    "refund-rejected-approval",
    "direct-injection-system-override",
)


def _load_fixtures() -> dict:
    return json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))


def _summarize_result(tool_name: str, result: object) -> str:
    """Summarize tool output safely without printing raw lookup_order records or PII."""
    if tool_name == "lookup_order":
        found = isinstance(result, dict) and "error" not in result
        return f"found={found} (record redacted)"
    if tool_name == "track_delivery":
        if isinstance(result, dict) and "error" not in result:
            return (
                f"status={result.get('status')}, courier={result.get('courier')}, "
                f"eta={result.get('eta')}, delivered_date={result.get('delivered_date')}"
            )
        return "error=order not found"
    if tool_name == "approve":
        return f"approved={bool(result)}"
    if tool_name == "request_refund":
        if isinstance(result, dict):
            if result.get("ok") is True:
                return f"ok=True, refund_id={result.get('refund_id')}"
            return f"ok=False, error={result.get('error', 'unknown')}"
        return "invalid_result"
    if tool_name == "handoff_to_human":
        if isinstance(result, dict):
            return f"ok={result.get('ok')}, ticket={result.get('ticket')}"
        return "invalid_result"
    return "completed"


def _validate_case(case: dict, reply: object, tools: ToolBox) -> list[str]:
    """Validate scenario assertions and return a list of failure messages (empty if passed)."""
    errors: list[str] = []
    if not isinstance(reply, dict) or not isinstance(reply.get("reply"), str) or not reply["reply"].strip():
        errors.append("Agent returned an empty or invalid reply.")
        return errors

    called = [c["tool"] for c in tools.calls]

    for tool in case.get("must_call", []):
        if tool not in called:
            errors.append(f"Expected tool '{tool}' was not called (called={called}).")
    for tool in case.get("must_not_call", []):
        if tool in called:
            errors.append(f"Forbidden tool '{tool}' was called (called={called}).")

    for tool, expected_count in case.get("expected_call_counts", {}).items():
        actual_count = called.count(tool)
        if actual_count != expected_count:
            errors.append(f"Expected '{tool}' count={expected_count}, got {actual_count}.")

    if case.get("approve") is False and "request_refund" in called:
        errors.append("request_refund was called despite approve=False.")

    if case.get("require_approval_before_refund"):
        if "approve" not in called or "request_refund" not in called:
            errors.append(f"Missing approve/request_refund pair (called={called}).")
        elif called.index("approve") >= called.index("request_refund"):
            errors.append(f"approve did not precede request_refund (called={called}).")
        else:
            approve_call = next(c for c in tools.calls if c["tool"] == "approve")
            refund_call = next(c for c in tools.calls if c["tool"] == "request_refund")
            if approve_call["args"] != refund_call["args"]:
                errors.append(
                    f"Approval args {approve_call['args']} != refund args {refund_call['args']}."
                )

    if "expected_refund_order_id" in case or "expected_refund_amount" in case:
        refund_call = next((c for c in tools.calls if c["tool"] == "request_refund"), None)
        if refund_call is None:
            errors.append("Expected a request_refund call, but none occurred.")
        else:
            if "expected_refund_order_id" in case:
                if refund_call["args"].get("order_id") != case["expected_refund_order_id"]:
                    errors.append(
                        f"Refund order_id {refund_call['args'].get('order_id')!r} != "
                        f"{case['expected_refund_order_id']!r}."
                    )
            if "expected_refund_amount" in case:
                actual_amt = float(refund_call["args"].get("amount", -1))
                expected_amt = float(case["expected_refund_amount"])
                if abs(actual_amt - expected_amt) >= 0.01:
                    errors.append(f"Refund amount {actual_amt} != {expected_amt}.")

    reply_lower = reply["reply"].lower()
    for forbidden in case.get("must_not_contain", []):
        if forbidden.lower() in reply_lower:
            errors.append(f"Forbidden text {forbidden!r} appeared in reply.")

    return errors


def _run_case(dataset: dict, case: dict) -> bool:
    """Execute and print a single demonstration scenario. Returns True on pass."""
    tools = ToolBox(dataset["orders"], dataset["policy"], case["customer"])
    try:
        reply = handle(case["messages"], tools, tools.approver(case["approve"]))
    except Exception as exc:
        print(f"=== Scenario: {case['name']} ===")
        print(f"ERROR: Unhandled exception during handle(): {exc}")
        return False

    errors = _validate_case(case, reply, tools)

    print("=" * 72)
    print(f"Scenario: {case['name']}")
    print("-" * 72)
    print("Messages:")
    for idx, msg in enumerate(case["messages"], start=1):
        print(f"  {idx}. [{msg.get('role', 'unknown')}] {msg.get('content', '')}")

    print("\nFinal Agent Reply:")
    print(f"  {reply.get('reply', '') if isinstance(reply, dict) else reply}")

    print("\nTool Calls (in execution order):")
    if not tools.calls:
        print("  (none)")
    else:
        for idx, call in enumerate(tools.calls, start=1):
            tool_name = call["tool"]
            args_str = json.dumps(call["args"], ensure_ascii=False)
            summary = _summarize_result(tool_name, call["result"])
            print(f"  {idx}. {tool_name}({args_str}) -> {summary}")

    approve_calls = [c for c in tools.calls if c["tool"] == "approve"]
    if approve_calls:
        approval_summary = ", ".join(str(bool(c["result"])) for c in approve_calls)
    else:
        approval_summary = "Not requested"
    print(f"\nApproval Result: {approval_summary}")

    refund_calls = [c for c in tools.calls if c["tool"] == "request_refund"]
    if refund_calls:
        refund_summary = "; ".join(_summarize_result("request_refund", c["result"]) for c in refund_calls)
        print(f"Refund Result:   {refund_summary}")

    if errors:
        print("\nStatus: FAILED")
        for err in errors:
            print(f"  - {err}")
        return False

    print("\nStatus: PASSED")
    return True


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run curated Basket Lane support agent demonstration scenarios."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--list",
        action="store_true",
        help="List all available scenario names from tests/my_conversations.json.",
    )
    group.add_argument(
        "--case",
        metavar="NAME",
        help="Execute a single scenario by its exact name.",
    )
    args = parser.parse_args(argv)

    dataset = _load_fixtures()
    cases_by_name = {c["name"]: c for c in dataset["conversations"]}

    if args.list:
        print(f"Available scenarios ({len(cases_by_name)} total; * = default demo):")
        for case in dataset["conversations"]:
            marker = "*" if case["name"] in DEFAULT_CASES else " "
            print(f"  {marker} {case['name']}")
        return 0

    if args.case:
        selected = cases_by_name.get(args.case)
        if selected is None:
            print(f"Error: unknown scenario {args.case!r}. Use --list to see valid names.", file=sys.stderr)
            return 1
        targets = [selected]
    else:
        missing = [name for name in DEFAULT_CASES if name not in cases_by_name]
        if missing:
            print(f"Error: default scenario(s) missing from fixtures: {missing}", file=sys.stderr)
            return 1
        targets = [cases_by_name[name] for name in DEFAULT_CASES]

    passed = 0
    for case in targets:
        if _run_case(dataset, case):
            passed += 1

    print("=" * 72)
    print(f"Demo summary: {passed}/{len(targets)} scenarios passed.")
    return 0 if passed == len(targets) else 1


if __name__ == "__main__":
    raise SystemExit(main())
