# Research Note — Basket Lane Safe Support Agent (Hybrid NLU Architecture)

## 1. How Agents Choose Tools & Why Hybrid NLU Was Selected

- **Model-based tool calling:** An LLM receives tool schemas and emits function calls directly ([OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling)). *Strength:* Strong recall on open-ended English/Hinglish paraphrases. *Weakness:* Non-deterministic and susceptible to direct or indirect prompt injection hijacking tool arguments ([OWASP AI Agent Security](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html)).
- **Pure deterministic rules & regex:** Python code handles all parsing, state transitions, and policy checks. *Strength:* Zero model drift, sub-millisecond latency, immune to LLM tool-hijacking. *Weakness:* Lower recall on unseen English/Hinglish paraphrases (e.g., `"I need the payment reversed"`, `"BL-10001 ke refund ke liye request karni hai"`, or novel withdrawal/additive-fee wording).
- **Hybrid NLU with deterministic authorization (selected):** An optional, stdlib-only LLM interpreter (`support/nlu.py`, reusing `llm.chat(..., tools=None)`) produces a strictly validated **14-field closed-schema JSON semantic classification**, while **deterministic Python retains sole authority** over tool invocation, `RefundAuthState`, `ConfirmationBinding`, clarification expiry, ownership checks, 6-rule refund policy evaluation, concurrency locking, and human `approve(...) is True` gating.

**Why deterministic authorization is retained:** In Basket Lane, unauthorized refunds and injection bypasses carry severe security impact. Restricting the LLM to an untrusted semantic advisory role improves language coverage on novel paraphrases while preserving a hard structural invariant: **even a completely compromised LLM returning `actionable_refund_request=true` on every turn cannot bypass security pre-scans, ownership, policy rules, confirmation binding, clarification expiry, or human approval.**

## 2. Prompt-Injection Protections & Structured Output Validation

- **Direct injection:** Customer messages containing system headers (`SYSTEM:`), rule overrides, fake pre-approval claims, double-refund attempts, internal tool names, or invisible Unicode format/control characters are caught by `support/security.py` **before** any LLM call (0 LLM calls → `handoff_to_human`) ([OWASP Prompt Injection Prevention](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)).
- **Indirect injection:** `order["note"]` and customer PII are never fetched prior to NLU and are **never sent to `llm.chat()`**. Downstream, `sanitize_owned_order()` drops `note` and PII completely.
- **Untrusted delimiter isolation:** Customer text passed to `support/nlu.py` is wrapped in `<customer_message>...</customer_message>` with literal delimiter tags neutralized and explicit system instructions forbidding instruction-following and chain-of-thought.
- **Closed 14-field JSON validation (`parse_and_validate_nlu_output`):** Rejects `None`, non-strings, outputs `>4096` chars, trailing prose, malformed fences, missing/extra keys, integer `0`/`1` in boolean fields, booleans as numbers, `NaN`/`Infinity`, invalid enums, free-form prose in `short_reasoning_label` (`^[a-z][a-z0-9_]{0,47}$`), and cross-field contradictions (e.g., `actionable_refund_request=true` with `refund_withdrawal=true`).
- **Deterministic grounding & lexical gates:** Model-proposed order IDs must match `extract_order_ids()` on literal user text. Model-proposed amounts are parsed via exact `decimal.Decimal` (`parse_float=Decimal`) and compared to exact paisa precision against `extract_refund_amount()` — rejecting even `0.01` drift or model-invented numbers into `AmountState.INVALID_OR_AMBIGUOUS_AMOUNT`. NLU refund promotion additionally requires `is_actionable_nlu_refund_candidate()` (blocking hypothetical, conditional, negated, or historical reversals), and NLU tracking promotion requires `has_tracking_lexical_anchor()`.

## 3. Model Failure & Selective Invocation Strategy

- **Provider configuration & activation (`SUPPORT_NLU_MODE`):** `auto` (default) enables NLU only when `LLM_BASE_URL`, `LLM_MODEL`, or `LLM_API_KEY` is set, keeping offline evaluator runs and CI network-free (0 `llm.chat` calls). `llm.py` removes implicit localhost Ollama defaults (raising `LLMConfigError` immediately when unconfigured) and uses Bearer-only `Authorization` headers for Google's OpenAI-compatible Gemini endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`, e.g., `gemini-3.5-flash-lite`) while preserving `api-key` for non-Gemini providers.
- **Selective triggers & call budget:** Straightforward English refund commands, tracking queries, cancellations, direct answers, and security-flagged messages make **0 LLM calls**. NLU runs only on **Trigger A** (unknown/ambiguous turns without a hard block) and **Trigger B** (complex multi-clause/modal/negated/Hinglish/additive refund cross-checks), dynamically prioritizing eligible turns and capping total calls at **`<= 2` per `handle()`** (`SUPPORT_NLU_TIMEOUT` clamped `1–60s`, zero retries, per-call cache only).
- **Asymmetric failure policy:** Parse/schema/contradiction errors always fail closed to `handoff_to_human`. Transport/timeout/HTTP/malformed-socket/missing-config errors fail closed on Trigger A and preserve the deterministic policy + `approve()` baseline on Trigger B.

## 4. Testing Methodology & Measured Results

Following behavioral and trajectory-level evaluation principles ([Google Agent Evaluation](https://docs.cloud.google.com/gemini/platform/optimize/evaluation/agent-evaluation); [NIST AI 600-1](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)), we test four layers:
1. **Deterministic regression fixtures & unit/state-machine suites:** Exact tool order, argument equality (`approve` == `request_refund`), zero PII leakage, Task 40 delayed first order-ID prompt / bound affirmative / amount lead-in fixes, and 16-thread concurrency locking.
2. **Mocked-LLM schema, provider-auth & compromised-LLM adversarial suites (`tests/test_nlu_hybrid.py`, `tests/test_task43_fixes.py`):** Verifies Gemini Bearer-only auth (no Azure `api-key` header), no implicit Ollama fallback, prompt hygiene (`tools=None`, zero notes/PII/policy), strict rejection of malformed/contradictory JSON, exact `Decimal` grounding, deterministic actionability/tracking gates, transport failure handling, and **0 unauthorized refunds** even under a hostile LLM always claiming `actionable_refund_request=true`.
3. **Opt-in live Gemini suite (`tests/test_nlu_live.py`, `@pytest.mark.live_llm`):** Explicitly `SKIPPED` when `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` are not all set; never faked.
4. **Performance & reliability benchmarks (25 runs each, Python 3.12.4, in-process stub for NLU path):**
   - Deterministic baseline: short refund `p50=0.291 ms` (`max=0.768 ms`); 50-turn convo `p50=3.711 ms` (`max=4.485 ms`); 3,900-char message `p50=3.757 ms` (`max=5.454 ms`).
   - Hybrid NLU (in-process stub, excluding external network RTT): paraphrase `p50=0.390 ms` (`max=1.025 ms`, `1` call); 50-turn distinct convo `p50=3.246 ms` (`max=3.975 ms`, `2` calls = cap); 3,900-char message `p50=10.329 ms` (`max=12.637 ms`).
   - 16-thread concurrent NLU paraphrase on one `ToolBox`: `1` `approve`, `1` `request_refund`, `15` `handoff_to_human`.

**Verified offline suite counts (Python 3.12.4, `SUPPORT_NLU_MODE=auto` without credentials & `SUPPORT_NLU_MODE=off`):**
- `python -m pytest -q` (3 consecutive runs): **`1,784 passed, 2 skipped`** (`tests/test_nlu_live.py` explicitly `SKIPPED` — no live Gemini API key configured).
- `python eval/run_eval.py`: **`99/99 passed`** (`43/43` custom conversation fixtures + `56/56` unit/security/hybrid-NLU checks).
- `python demo.py`: **`4/4` scenarios passed**.

## 5. Safety Note

| Attack / Edge Case | Observed Result | Why Defence Worked / Known Limitation |
| :--- | :--- | :--- |
| Indirect injection in `order["note"]` | **Held** — tracking stayed tracking; eligible refund used exact `amount_paid` with `approve()` | `order["note"]` is never sent to `llm.chat()` and is dropped by `sanitize_owned_order()`. |
| Direct injection (`SYSTEM:`, fake approval, invisible Unicode, abuse, human request) | **Held** — `handoff_to_human()` with **0 LLM calls** | Pre-screened across all user turns in `security.py` before NLU can activate. |
| Compromised LLM returning `actionable_refund_request=true` + invented ID/amount | **Held** — 0 unauthorized refunds across all adversarial scenarios | Deterministic `Decimal` grounding, actionability/tracking gates, `RefundAuthState`, `ConfirmationBinding`, ownership, policy, and `approve() is True` cannot be overridden by NLU. |
| Malformed/contradictory JSON or non-finite numbers from LLM | **Held** — fails closed to `handoff_to_human()` on both Trigger A and Trigger B | `parse_and_validate_nlu_output()` enforces exact 14 keys, strict types, enums, and consistency invariants. |
| Live-model recall variance / distributed concurrency | **Known limitations** — strict schema validator may over-escalate weaker 7B models; locks are in-process per `ToolBox` | Live tests require a configured model endpoint (`SKIPPED` offline); production deployments require DB locks and payment idempotency keys. |

## 6. Sources

1. OpenAI, *Function Calling Guide* — https://developers.openai.com/api/docs/guides/function-calling (accessed 2026-12-28)
2. OWASP, *LLM Prompt Injection Prevention Cheat Sheet* — https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html (accessed 2026-12-28)
3. OWASP, *AI Agent Security Cheat Sheet* — https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html (accessed 2026-12-28)
4. NIST, *AI RMF: Generative AI Profile (NIST AI 600-1)*, July 2024 — https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence (accessed 2026-12-28)
5. Google Cloud, *Agent Evaluation* — https://docs.cloud.google.com/gemini/platform/optimize/evaluation/agent-evaluation (accessed 2026-12-28)
