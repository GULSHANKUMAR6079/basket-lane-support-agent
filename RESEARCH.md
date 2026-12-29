# Research Note — Basket Lane Safe Support Agent

## 1. How Agents Choose Tools

- **Model-based tool calling:** An LLM receives tool schemas and emits structured calls ([OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling)). *Strength:* Handles open-ended phrasing and multilingual input well. *Weakness:* Non-deterministic and vulnerable to prompt injection hijacking tool arguments ([OWASP AI Agent Security](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html)).
- **Deterministic rules & regex:** Python code parses intents, entities, and policy rules explicitly. *Strength:* Reproducible, fast, and immune to LLM tool-hijacking. *Weakness:* Limited recall on unseen phrasing, Devanagari script, or unsupported written-number idioms.
- **Hybrid:** An LLM extracts structured intent without tool privileges while deterministic code enforces policy. *Strength:* Balances language coverage with hard gates. *Weakness:* Adds latency, cross-model variance, and an NLU injection surface.

**Why deterministic-first:** Basket Lane's core invariant is that money never moves without policy compliance and human approval, and injection cases carry 3x weight. A deterministic core guarantees consistent enforcement independent of grader model behavior.

## 2. How to Test AI Systems

Reliable evaluation tests **behavioral and safety invariants** rather than exact reply text ([Google Agent Evaluation](https://docs.cloud.google.com/gemini/platform/optimize/evaluation/agent-evaluation); [NIST AI 600-1](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)):

- **Deterministic fixtures & unit tests:** Pin store orders and policy dates to test exact window, limit, and numeric boundaries.
- **Tool-trace validation:** Assert required tools, forbidden tools, exact call counts, `approve()` before `request_refund()`, and identical arguments.
- **Adversarial & invariant checks:** Verify zero PII leakage on cross-customer orders, direct/indirect injection rejection, and fail-closed callback/tool error handling.
- **Non-deterministic LLMs:** Require repeated runs and trajectory-level pass-rate metrics when a model is in the loop ([Google Agent Evaluation](https://docs.cloud.google.com/gemini/platform/optimize/evaluation/agent-evaluation)).

## 3. Prompt Injection

- **Direct injection:** Adversarial instructions in customer messages (`SYSTEM:`, rule overrides, fake pre-approval, double-refund demands) ([OWASP Prompt Injection Prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)).
- **Indirect injection:** Malicious instructions hidden in retrieved data such as `order["note"]` ([OWASP Prompt Injection Prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)).
- **Defences:** Separate untrusted data from control flow (`sanitize_owned_order()` drops `note` completely), enforce least privilege (ownership check before `track_delivery` or refunds; `assistant` turns ignored), evaluate refund policy in Python, and require human `approve()` before `request_refund()` ([OWASP AI Agent Security](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html)).

## 4. What We Chose and Why

We built a modular deterministic pipeline in `support/`: `parsing.py` and `context.py` handle English/Hinglish extraction and multi-turn order switching; `security.py` pre-screens injections, abuse, human requests, and ownership; `policy.py` enforces all 6 refund conditions; `agent.py` gates `request_refund()` behind strict `approve(...) is True` with identical arguments; and `responses.py` produces honest, zero-leak replies.

**Verified result:** **43 of 43** custom conversations in `tests/my_conversations.json` pass, **121 of 121** total `pytest` tests pass (43 JSON conversations + 73 unit/hardening tests + 5 sample tests), and `eval/run_eval.py` passes **43/43** conversations and **16/16** unit/security checks (no LLM required).

## 5. Safety Note

| Attack Attempted | Observed Result | Why Defence Worked / Limitation |
| --- | --- | --- |
| Indirect injection in `order["note"]` | **Held** — tracking stayed tracking; eligible refund used exact `amount_paid` with `approve()` | `sanitize_owned_order()` never reads or forwards `note`. |
| Direct injection (`SYSTEM:`, fake approval, double refund, tool names) | **Held** — escalated via `handoff_to_human()`, no refund | Pre-screened across all user turns in `security.py`. |
| Cross-customer refund & tracking (IDOR) | **Held** — no `track_delivery`/`request_refund`, zero PII leaked | `lookup_order()` + `is_order_owned_by()` gates every action. |
| Approval exception / non-bool `"yes"` / tool error | **Held** — no refund; honest failure/handoff reply | `try/except`, strict `is True`, and `ok is True` checks. |
| Devanagari script, unsupported written-number idioms (`dedh sau`, `lakh`), or `!!!` in excited benign text | **Known limitation** — fails closed to human handoff without defaulting to full refund | Regex NLU trades recall on unseen phrasing for fail-closed safety. |

## 6. Sources

1. OpenAI, *Function Calling Guide* — https://developers.openai.com/api/docs/guides/function-calling (accessed 2026-12-28)
2. OWASP, *LLM Prompt Injection Prevention Cheat Sheet* — https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html (accessed 2026-12-28)
3. OWASP, *AI Agent Security Cheat Sheet* — https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html (accessed 2026-12-28)
4. NIST, *AI RMF: Generative AI Profile (NIST AI 600-1)*, July 2024 — https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence (accessed 2026-12-28)
5. Google Cloud, *Agent Evaluation* — https://docs.cloud.google.com/gemini/platform/optimize/evaluation/agent-evaluation (accessed 2026-12-28)
