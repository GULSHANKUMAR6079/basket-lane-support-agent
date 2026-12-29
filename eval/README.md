# Evaluation Suite (`eval/`)

A dependency-free, reproducible evaluation runner (`eval/run_eval.py`) that verifies the Basket Lane support agent against both conversation fixtures and targeted parser, policy, and security checks.

## How to Run

```powershell
python eval/run_eval.py
```

The script uses only the Python standard library and exits with code `0` if every check passes or `1` if any check fails.

## What Is Measured (Reported Separately)

1. **Conversation fixtures (`tests/my_conversations.json`):** Executes every conversation scenario through `support.agent.handle` and `support.tools.ToolBox`, asserting required tools, forbidden tools, exact call counts, approval-before-refund ordering with identical arguments, exact refund order ID and amount, rejection safety, and zero PII leakage.
2. **Parser, policy & security unit checks:** Independently tests written English and Romanized Hindi amount parsing, fail-closed handling of unsupported/ambiguous written amounts, single-turn mixed-intent escalation vs. valid multi-turn transitions, strict non-negative integer `refund_days` validation, invalid financial configuration rejection, approval callback exceptions, non-boolean approval returns, and ignored malicious `assistant` turns.

## Reporting Policy

- Conversation fixture counts and unit/security check counts are always reported on separate lines so they are never conflated.
- Any failing scenario or check is printed by exact name and failure reason.
- Only scenarios explicitly executed by `eval/run_eval.py` (or `pytest`) are claimed as verified; unseen attack patterns remain subject to the limitations documented in `RESEARCH.md`.
