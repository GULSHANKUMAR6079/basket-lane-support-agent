# Basket Lane Safe Customer Support Agent — AZ4C Campus Assignment (Level 5)

A modular, security-first **hybrid customer support agent** for **Basket Lane** (a simulated online store) combining a **deterministic authorization, state-machine, policy, and tool-execution core** with an **optional, stdlib-only LLM Natural Language Understanding (NLU) interpreter** via `llm.py`.

> **Assignment Contract:** Preserves `support/agent.py`, `handle(conversation, tools, approve) -> dict`, and `llm.chat(...)`, leaves `support/tools.py` and generated data files completely untouched, requires **no runtime third-party dependencies** (`requirements.txt` contains only `pytest`), and enforces all financial policy, ownership, confirmation, and approval decisions strictly in deterministic Python code — never in an LLM.

---

## 1. Architecture Overview

The agent separates **untrusted natural-language interpretation** from **trusted state-machine control and money movement**:

```mermaid
flowchart TD
    A["conversation (list of turns)"] --> B["security.py: check_input_limits() & security pre-scan"]
    B -- "Injection / Abuse / Human Request / Limit Failure" --> H1["handoff_to_human (0 LLM calls)"]
    B -- "Clean" --> C["context.py: analyze_conversation()"]
    C --> D["Deterministic parsing.py: order IDs, amounts, quotes, intent, ConfirmationBinding, clarification expiry"]
    D --> E{"Optional NLU enabled & Trigger A (unknown/ambiguous) or Trigger B (complex refund)?"}
    E -- "No (offline / straightforward / direct reply / hard block)" --> G["Deterministic RefundAuthState transition"]
    E -- "Yes (max 2 calls / handle())" --> F["support/nlu.py -> llm.chat(tools=None, temp=0.0, timeout=1..60s)"]
    F --> F2["Strict 14-field closed-schema validator + exact Decimal grounding + deterministic actionability/tracking gates"]
    F2 -- "Parse/Schema Error or Contradiction" --> H2["Fail closed -> AMBIGUOUS_OR_INVALID -> handoff_to_human"]
    F2 -- "Validated Advisory Signal" --> G
    G -- "Not FRESH_COMMAND / CONFIRMED (or cancel / closed / ambiguous / unknown)" --> H3["Clean cancel / ack / handoff_to_human"]
    G -- "Track or Authorized Refund" --> I["tools.lookup_order(order_id)"]
    I --> J{"Returned ID matches & owned by tools.customer?"}
    J -- No --> H4["handoff_to_human + zero-leak reply"]
    J -- Yes --> K["sanitize_owned_order() drops note & PII"]
    K --> L{"Intent?"}
    L -- track --> M["tools.track_delivery(order_id) + schema check -> format_tracking_reply()"]
    L -- refund --> N["Per-(ToolBox, order_id) lock + duplicate refund check"]
    N --> O["policy.py: evaluate_refund_policy() (all 6 rules + AmountState)"]
    O -- Ineligible --> H5["handoff_to_human(reason)"]
    O -- Eligible --> P["approve(order_id, amount, reason)"]
    P -- "Exception" --> H6["handoff_to_human(reason)"]
    P -- "Not strictly True" --> Q["format_refund_rejected_reply()"]
    P -- "is True" --> R["tools.request_refund(**same_args)"]
    R -- "ok is True" --> S["format_refund_approved_reply()"]
    R -- "Error / False" --> H7["handoff_to_human + honest failure reply"]
```

---

## 2. Deterministic vs. LLM Responsibilities

| Capability | Deterministic Python Core | Optional LLM NLU (`support/nlu.py`) |
| :--- | :---: | :---: |
| Input limits, prompt-injection, invisible Unicode, abuse, human-request pre-scan | **Sole authority** | Never invoked when pre-blocked; can only *add* human-handoff escalation |
| Order-ID extraction, malformed-ID detection, multi-order conflict detection | **Sole authority** | Advisory candidates only; ungrounded/fabricated IDs rejected |
| Financial amount parsing, currency/range/arithmetic/Unicode validation, `AmountState` | **Sole authority** | Advisory scope/candidates only; model numbers never trusted without deterministic match |
| `RefundAuthState`, `ConfirmationBinding`, clarification expiry, order-switch resets | **Sole authority** | Cannot mutate, bypass, or revive states |
| Semantic disambiguation of novel English/Hinglish paraphrases & complex refund safety vetoes | Baseline regex/grammar + deterministic actionability/tracking gates | **Optional advisory interpreter** (Trigger A & Trigger B, max 2 calls/`handle()`, exact `Decimal` grounding) |
| Ownership verification (`lookup_order` + `is_order_owned_by`) & `sanitize_owned_order()` | **Sole authority** | Never receives order records, `note`, email, or PII |
| Refund policy (`evaluate_refund_policy`), human `approve() is True`, `request_refund()`, locking | **Sole authority** | Never receives `tools`, `ToolBox`, `policy`, or `approve` |
| Customer-facing replies (`support/responses.py`) | **Sole authority** | Never generates customer-visible text |

---

## 3. Setup, Execution Paths & Gemini Configuration (Windows PowerShell)

**Prerequisites:** Python 3.10+ (GitHub Actions workflow is configured for Python 3.10, 3.11, 3.12, and 3.13). No Ollama, local Qwen installation, Gemini API key, or `.env` file is required for offline evaluation.

```powershell
# 1. Install test dependency (zero runtime third-party dependencies)
pip install -r requirements.txt

# 2. Generate local synthetic store data (gitignored)
python data/generate.py --me your.email@example.com
```

### Supported Execution Paths

#### Path 1 — Default Deterministic Execution (No Credentials Required)

This is the default offline and evaluator path when `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` are unset (and `SUPPORT_NLU_MODE` is unset, `auto`, or `off`). It makes **zero `llm.chat()` calls** and **zero network calls**, and requires no `.env` file or local Ollama daemon.

```powershell
# Default auto mode without credentials (0 LLM calls, 0 network calls)
python -m pytest -v
python eval/run_eval.py
python demo.py
```

#### Path 2 — Optional Live Gemini NLU (User-Supplied API Key)

`support/nlu.py` reuses `llm.chat(messages, tools=None, temperature=0.0, timeout=bounded)` directly. For Google's OpenAI-compatible Gemini endpoint, `llm.py` sends **only** `Authorization: Bearer <LLM_API_KEY>` and `Content-Type: application/json` (no Azure `api-key` header, no query-string key, and no key in logs or exceptions). Set variables directly in your PowerShell session rather than creating a `.env` file:

```powershell
$env:LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
$env:LLM_MODEL = "gemini-3.5-flash-lite"
$env:LLM_API_KEY = "<your-gemini-api-key>"
$env:SUPPORT_NLU_MODE = "on"   # Use "auto" for ordinary evaluator execution

# Run opt-in live Gemini smoke tests
python -m pytest -v -m live_llm tests/test_nlu_live.py
```

To return to offline deterministic mode in the same PowerShell session:

```powershell
Remove-Item Env:LLM_BASE_URL, Env:LLM_MODEL, Env:LLM_API_KEY, Env:SUPPORT_NLU_MODE -ErrorAction SilentlyContinue
```

### Environment Variables & Offline Evaluator Behavior

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LLM_BASE_URL` | *(unset — required for live LLM)* | OpenAI-compatible base URL (e.g., `https://generativelanguage.googleapis.com/v1beta/openai/`, Azure OpenAI `/openai/v1`, or explicit `http://localhost:11434/v1`) |
| `LLM_MODEL` | *(unset — required for live LLM)* | Model or deployment name (e.g., `gemini-3.5-flash-lite`) |
| `LLM_API_KEY` | *(unset — required for non-local endpoints)* | Provider API key (Bearer-only on Gemini endpoints; Bearer + `api-key` preserved for non-Gemini providers such as Azure OpenAI; optional only for explicit `localhost` endpoints) |
| `LLM_EXTRA` | `{}` | Optional JSON object merged into request body (e.g., `{"reasoning_effort": "none"}`) |
| `SUPPORT_NLU_MODE` | `auto` | Controls hybrid NLU activation: `auto`, `on`, or `off` (invalid values fail safe to `off`) |
| `SUPPORT_NLU_TIMEOUT` | `15` | Per-call timeout in seconds, clamped to `[1, 60]` (overrides `llm.py`'s `120s` default) |

**No implicit Ollama fallback:**
- **`SUPPORT_NLU_MODE` unset or `auto` with no `LLM_*` credentials:** Zero `llm.chat()` calls, zero network calls; runs 100% deterministically.
- **`SUPPORT_NLU_MODE=off`:** Disables NLU unconditionally, even if `LLM_*` variables are exported.
- **`SUPPORT_NLU_MODE=on` without `LLM_BASE_URL` / `LLM_MODEL` (or remote without `LLM_API_KEY`):** Does **not** silently connect to `localhost:11434`. `llm.chat()` raises `LLMConfigError` immediately (0 socket attempts), which `support/nlu.py` translates into `NLUStatus.TRANSPORT_ERROR` (`error_code="provider_not_configured"`) and applies deterministic fail-safe behavior.
- **`SUPPORT_NLU_MODE=on` (or `auto`) with explicit Gemini settings:** Calls the configured Gemini OpenAI-compatible endpoint using Bearer-only authentication.
- **Invalid `SUPPORT_NLU_MODE` value:** Deterministically falls back to `off`.

---

## 4. Failure Behavior

| Condition | Trigger A (deterministic `unknown`/`ambiguous` paraphrase) | Trigger B (complex deterministic `refund` safety cross-check) |
| :--- | :--- | :--- |
| **Malformed JSON, `content=None`, extra/missing keys, wrong types, `NaN`/`Inf`, CoT prose, schema contradiction** | **Fail closed** → `handoff_to_human` (0 `approve`, 0 `request_refund`) | **Fail closed** → `handoff_to_human` (0 `approve`, 0 `request_refund`) |
| **Transport / timeout / HTTP 4xx–5xx / incomplete HTTP response / missing provider config / invalid `LLM_EXTRA`** | **Fail closed** → `handoff_to_human` | **Preserve deterministic baseline** (transport unavailability is not evidence of withdrawal; deterministic policy + `approve()` gates still govern) |
| **Ungrounded model order ID, exact `Decimal` amount mismatch, or missing deterministic actionability/tracking gate** | **Fail closed** → `handoff_to_human` | **Fail closed** → `handoff_to_human` (never uses model-invented numbers, rejects even 1-paisa drift, never promotes negated/conditional/historical text) |
| **NLU call budget (`MAX_NLU_CALLS_PER_HANDLE = 2`)** | Bounded to at most the last 2 user turns per `handle()` | Bounded to at most 2 calls total per `handle()`, zero retries in `support/nlu.py` |

Raw provider errors, stack traces, API keys, and URLs are never included in customer-facing replies or handoff reasons.

---

## 5. Running Tests, Evaluation & Demo (Windows PowerShell)

```powershell
# Byte-compile check
python -m compileall -q support tests eval demo.py llm.py

# Run complete offline test suite (unit, adversarial, mocked hybrid NLU; live tests auto-skip offline)
python -m pytest -v

# Explicitly run offline deterministic verification
$env:SUPPORT_NLU_MODE="off"; python -m pytest -q

# Run dependency-free evaluation suite (43 fixtures + 56 unit/security/hybrid checks)
python eval/run_eval.py

# Run curated CLI demonstration
python demo.py

# Opt-in live Gemini tests (auto-skips unless LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY are set)
python -m pytest -v -m live_llm tests/test_nlu_live.py
```

---

## 6. Verified Results

- **Byte-compile:** `python -m compileall -q support tests eval demo.py llm.py` → exit `0`.
- **Full `pytest` suite (offline `auto` mode, 3 consecutive runs, Python 3.12.4):** **`1,784 passed, 2 skipped`**.
- **Explicit deterministic mode (`SUPPORT_NLU_MODE=off`):** **`1,784 passed, 2 skipped`** (zero LLM or network calls).
- **Live Gemini smoke tests (`tests/test_nlu_live.py`, `@pytest.mark.live_llm`):** **`SKIPPED` (`2 skipped`)** — no live Gemini API credentials are set in this workspace or CI environment; live validation has not been executed and is not substituted with mocked results.
- **Standalone evaluation (`python eval/run_eval.py`):** **`99/99 passed`** (`43/43` conversation fixtures in `tests/my_conversations.json` + `56/56` parser, policy, authorization, and mocked hybrid-NLU checks).
- **Demonstration runner (`python demo.py`):** **`4/4` scenarios passed**.

---

## 7. Repository Structure

```text
.
├── .github/workflows/tests.yml         # GitHub Actions CI (Python 3.10–3.13, offline deterministic)
├── .gitignore                          # Excludes generated store data, caches, .env
├── conftest.py                         # Adds repo root to sys.path and registers live_llm marker
├── demo.py                             # CLI demonstration runner
├── llm.py                              # OpenAI-compatible stdlib client (Gemini Bearer-only auth; no implicit Ollama fallback)
├── requirements.txt                    # pytest only
├── README.md                           # Project architecture, setup, failure behavior & test guide
├── RESEARCH.md                         # Concise research note, hybrid NLU rationale, safety & measured results
├── docs/
│   └── DEMO_SCRIPT.md                  # <5-minute live demonstration script
├── data/
│   └── generate.py                     # Deterministic generator for data/orders.json & policy.json
├── eval/
│   ├── README.md                       # Evaluation suite guide
│   └── run_eval.py                     # Dependency-free evaluation runner (99 checks)
├── support/
│   ├── agent.py                        # handle(conversation, tools, approve) entrypoint
│   ├── context.py                      # Deterministic RefundAuthState, ConfirmationBinding & NLU fusion
│   ├── nlu.py                          # Optional stdlib-only NLU client, 14-field validator & Decimal grounding
│   ├── parsing.py                      # Deterministic English/Hinglish order, amount, quote, actionability & intent parsing
│   ├── policy.py                       # Deterministic 6-rule refund eligibility engine
│   ├── responses.py                    # Deterministic zero-leak reply formatters
│   ├── security.py                     # Input limits, injection, anger, human-request & ownership guards
│   └── tools.py                        # Provided ToolBox (unmodified)
└── tests/
    ├── my_conversations.json           # 43 self-contained normal & adversarial conversation fixtures
    ├── test_my_conversations.py        # Parametrized fixture harness with ordering & PII invariants
    ├── test_core_agent.py              # Core unit, policy, boundary & exception tests
    ├── test_sample.py                  # Provided sample tests against generated data
    ├── test_task40_fixes.py            # Delayed first order-ID prompt, bound affirmatives & lead-ins
    ├── test_nlu_hybrid.py              # Schema, Gemini auth, provider-config, compromised-LLM & transport tests
    ├── test_task43_fixes.py            # Actionability gate, exact Decimal grounding, tracking anchor & NLU budget tests
    ├── test_nlu_live.py                # Opt-in @pytest.mark.live_llm tests (auto-skipped without live credentials)
    └── test_*_fixes.py / regressions   # Cumulative adversarial regression suites (Tasks 11–39)
```

---

## 8. Security Limitations

- **No claim of 100% prompt-injection immunity:** Adversarial inputs can still attempt novel natural-language phrasing. The defence relies on layered containment — deterministic security pre-screening, untrusted data isolation, zero tool privileges for the LLM, strict grounding of order IDs and amounts, deterministic ownership and 6-rule policy evaluation, and mandatory `approve(...) is True` human confirmation.
- **Model-output variance under live LLMs:** Smaller local models without provider-enforced JSON schema modes may occasionally emit malformed JSON or inconsistent flags; the strict 14-field validator fails closed to `handoff_to_human`, trading recall for financial safety.
- **In-process concurrency scope:** Per-`(ToolBox, order_id)` locks prevent concurrent duplicate refunds within one Python process sharing a `ToolBox` instance (as constrained by unmodified `support/tools.py`). Multi-process or distributed production deployments require database locks and payment-gateway idempotency keys.
- **Live-model integration status:** When `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` are not all configured in the local/CI environment, `tests/test_nlu_live.py` is explicitly `SKIPPED` rather than simulated. Live Gemini end-to-end validation requires setting your own `LLM_API_KEY` in the shell environment.
- **Cross-version CI verification:** Local testing ran on Python 3.12.4 with static Python 3.10 AST checks; full Python 3.10–3.13 matrix validation runs on GitHub Actions once changes are pushed.

---

## 9. AI-Use Disclosure

- **AI coding assistants** (Google Antigravity and ChatGPT) were used for architecture design reviews, security auditing, implementation assistance, test authoring, and documentation drafting.
- The candidate reviewed, executed, audited, and verified the implementation and test suites locally.
