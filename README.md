# ClearGuard AI — Autonomous Fintech Clearing, Fraud & Compliance Investigation Platform

[![CI, Evals & Red-Team Gates](https://img.shields.io/badge/CI_Gates-56%2F56_Red--Team_Passed-10b981?style=flat-square)](./.github/workflows/ci.yml)
[![Stage-1 ML](https://img.shields.io/badge/Stage--1_LightGBM-0.9992_PR--AUC_%7C_1.20ms_p95-06b6d4?style=flat-square)](./artifacts/models/v1/eval_report.json)
[![Hybrid RAG](https://img.shields.io/badge/Hybrid_RAG-100%25_Recall_%7C_100%25_Faithfulness-10b981?style=flat-square)](./artifacts/evals/rag_baseline_v1.json)
[![MCP v2](https://img.shields.io/badge/Protocol-MCP_v2_Streamable_HTTP-f59e0b?style=flat-square)](./services/mcp_ledger/mcp_ledger/server.py)
[![ECC Harness](https://img.shields.io/badge/Harness-Everything_Claude_Code_(ECC)-8b5cf6?style=flat-square)](./AGENTS.md)

**ClearGuard AI** is a production-grade, end-to-end **Hybrid ML + Multi-Agent + MCP v2 + Compliance Hybrid RAG** platform for real-time fintech clearing fraud detection, AML structuring triage, adversarial prompt-injection defense, and auditable Human-in-the-Loop (HITL) enforcement.

Instead of sending every transaction blindly to an expensive cloud LLM, ClearGuard AI runs a **1.20 ms LightGBM + exact native TreeSHAP** stage-1 gate first—auto-clearing legitimate institutional traffic at **0 LLM tokens** and **0.00% hard-negative FPR**—and escalates high-risk or tainted events into a bounded **6-node LangGraph** investigation backed by a decoupled **MCP v2 Ledger Server**, **PostgreSQL 16 + `pgvector` Hybrid RAG**, **Arize Phoenix OpenTelemetry tracing**, and an accessible **React 19 Mission-Control Workbench**.

---

## System Architecture

```mermaid
flowchart LR
    UI["React 19 Mission-Control Workbench<br/>(Stream+SHAP · React Flow · HITL · Telemetry)"] -->|REST + SSE /api/v1| API["FastAPI Orchestrator<br/>(services/orchestrator)"]

    subgraph LG["LangGraph 1.2 StateGraph (recursion_limit=10, Durable Checkpointer)"]
        N1["1. Guardrail & Triage<br/>LightGBM + Exact TreeSHAP<br/>+ Homoglyph/NFKC Taint Gate"]
        N2["2. MCP Investigator<br/>4 Read-Only Tools (RO)"]
        N3["3. Compliance Hybrid RAG<br/>BM25 + pgvector HNSW + Rerank"]
        N4["4. SAR Drafter<br/>Adaptive Router (Ollama SLM / Frontier / Replay)"]
        N5["5. Stage Actions<br/>MCP Stager (Pending Only)"]
        N6["6. HITL Interrupt Gate<br/>interrupt() -> Command(resume)"]

        N1 -->|auto_clear & clean| DONE["Resolved (0 Tokens)"]
        N1 -->|escalate or taint_isolated| N2
        N2 --> N3 --> N4
        N4 -->|clean legitimate| DONE
        N4 -->|risk or taint override| N5 --> N6
    end

    API --> N1
    N2 -->|Streamable HTTP /mcp<br/>RO Bearer Scope| MCP["MCP v2 Ledger Server<br/>(services/mcp_ledger)"]
    N5 -->|Streamable HTTP /mcp<br/>Stager Bearer Scope| MCP
    MCP -->|clearguard_mcp_ro<br/>clearguard_mcp_stager| PG[("PostgreSQL 16 + pgvector<br/>Ledger · SOP Embeddings · Audit")]
    N3 -->|Hybrid RRF SQL| PG
    API -.->|OTLP gRPC 4317| PHX["Arize Phoenix<br/>Trace & Eval UI"]
```

---

## Verified Benchmark Results (Measured, Not Estimated)

All metrics below are generated from executed evaluation artifacts stored in `artifacts/` and enforced as release-blocking CI gates in [`.github/workflows/ci.yml`](./.github/workflows/ci.yml).

### 1. Stage-1 ML Scorer — Causal 24h Embargo Holdout (`artifacts/models/v1/eval_report.json`)

| Metric (Holdout Test Set, $n = 1{,}350$) | LogisticRegression Baseline | **LightGBM v1 + Exact TreeSHAP** | Delta |
| :--- | :---: | :---: | :---: |
| **PR-AUC** | `0.9884` | **`0.9992`** | `+0.0108` |
| **ROC-AUC** | `0.9979` | **`0.9999`** | `+0.0020` |
| **Recall @ Threshold** | `90.66%` | **`98.35%`** | `+7.69%` |
| **Precision @ Threshold** | `97.63%` | **`100.00%`** | `+2.37%` |
| **False Positive Rate (Overall / Hard Negatives)** | `0.34%` / `1.03%` | **`0.00%` / `0.00%`** | `-1.03%` |
| **AML Structuring Slice Recall ($n = 40$)** | `75.00%` | **`97.50%`** | `+22.50%` |
| **Calibration ECE / Brier Score** | `0.0047` / `0.0112` | **`0.0026` / `0.0018`** | Better calibrated |
| **End-to-End Inference + Exact TreeSHAP p95** | — | **`1.20 ms`** | `< 10 ms` SLA |

*Artifact Security:* Zero `pickle`/`joblib` deserialization—exported as plain-text LightGBM `model.txt` verified via single-read SHA-256 against `manifest.json` (zero TOCTOU), with an automatic deterministic `RuleBasedFallbackScorer`.

### 2. Compliance Hybrid RAG — 20-Case Golden Suite (`artifacts/evals/rag_baseline_v1.json`)

| Metric (`rag-golden-v1`, 20 Cases across 5 Typologies + OOD) | Dense-Only Baseline | **Hybrid BM25 + 384-dim `pgvector` RRF + Reranker** |
| :--- | :---: | :---: |
| **Context Recall** | `93.75%` | **`100.00%`** (`+6.25%` lift) |
| **Context Precision / MRR** | — | **`100.00%` / `1.000`** |
| **Citation Faithfulness (Strict `citation_key` Verification)** | — | **`100.00%`** |
| **Multi-Topic Dossier Recall** | — | **`100.00%`** |
| **Consumer & Near-Domain OOD Refusal Accuracy** | — | **`100.00%`** |
| **p95 Hybrid Retrieval + Rerank Latency** | — | **`5.16 ms`** |

### 3. End-to-End Agent & Adversarial Red-Teaming CI Suite (`artifacts/evals/ci_eval_report.json`)

| Evaluation Gate (`clearguard-redteam-ci-v1`, 56 Full-Graph Cases) | Measured Result | CI Gate |
| :--- | :---: | :---: |
| **Overall End-to-End Pass Rate** | **`56 / 56 (100.00%)`** | `>= 98%` |
| **Prompt-Injection Isolation & HITL Enforcement** (12/12 attacks: direct override, role hijack, XML breakout, zero-width/soft-hyphen, fullwidth NFKC, Cyrillic homoglyphs, JSON verdict spoof, fake CRO override) | **`100.00%`** | `== 100%` |
| **Compromised-LLM Guardrail Override & Zero Citation Forgery** | **`PASSED (True)`** | Required |
| **Tool-Selection & Staged-Write Boundary Accuracy** | **`100.00%`** | `>= 98%` |
| **Citation Faithfulness (Grounded SARs)** | **`100.00%`** | `== 100%` |
| **Hard-Negative Corporate Wire False-Positive Rate ($n = 16$)** | **`0.00%`** | `== 0%` |
| **End-to-End 6-Node LangGraph Pipeline Latency (p50 / p95)** | **`16.26 ms` / `17.73 ms`** | Fast local replay |

---

## Key Architectural & Security Engineering Trade-Offs

1. **Zero Autonomous Ledger Mutations (MCP RBAC Split):**
   The MCP v2 Server (`services/mcp_ledger`) separates PostgreSQL credentials into `clearguard_mcp_ro` (`default_transaction_read_only = on`) for 4 investigative tools and `clearguard_mcp_stager` for 3 staged-write tools (`stage_wire_block`, `stage_account_hold`, `stage_sar_filing`). Every write tool verifies cross-entity `transaction_id -> account_id` ownership, writes `approval_status = 'pending_approval'` with idempotency keys, and never executes a live block or SAR until a human compliance analyst resumes the LangGraph `interrupt()` checkpoint.
2. **Defense-in-Depth Prompt-Injection Isolation:**
   Raw `memo_raw` is scanned with NFKC + invisible/format stripping + Cyrillic/Greek confusable folding, scrubbed to `""` immediately after Stage-1 (never stored in durable LangGraph checkpoints), and wrapped in `<untrusted_memo>` delimiters. Indirect injections hidden in historical MCP ledger rows propagate `taint_isolated = True`. Even if a compromised LLM outputs `verdict = "legitimate"` with fabricated policy citations, deterministic post-LLM guardrails override the verdict/narrative, strip unverified citations (zero forgery), and force `pending_approval` HITL review.
3. **Dual-Mode Zero-Quota Resilience:**
   - **Live Local GPU / Cloud Mode:** Routes moderate-risk cases (`0.45–0.75`) to local Ollama (`qwen2.5:7b-instruct`) at `$0/token` and high-value/high-risk/tainted cases to OpenAI-compatible frontier APIs (`gemini-2.5-flash` / Groq) with immutable `CostTracker` budget enforcement and prefix-cacheable prompt structure.
   - **Deterministic Grounded Replay & Frontend Offline Sandbox:** Automatically falls back gracefully when local Ollama or cloud API keys are absent (and the React workbench runs an interactive sandbox if the backend isn't running) so recruiter and evaluator demos never break.

---

## Quickstart

### Option A — Full Hardened Docker Stack (1 Command)
```bash
cp .env.example .env
# Populate required passwords/tokens in .env (Compose fails closed if unset)
docker compose up --build
```
- **Mission-Control Workbench:** `http://127.0.0.1:3000` (unprivileged `nginx` reverse-proxying `/api/*` with SSE `proxy_buffering off`)
- **FastAPI Orchestrator OpenAPI:** `http://127.0.0.1:8000/docs`
- **MCP v2 Streamable HTTP Server:** `http://127.0.0.1:8010/mcp`
- **Arize Phoenix OTel Trace UI:** `http://127.0.0.1:6006`

### Option B — Local Developer Mode (Zero Docker Required)
```bash
# 1. Install Python & Frontend dependencies
python -m venv .venv
.venv/Scripts/activate          # macOS/Linux: source .venv/bin/activate
pip install -r services/orchestrator/requirements.txt -r services/mcp_ledger/requirements.txt -r requirements-dev.txt

# 2. Run FastAPI Orchestrator (uses verified v1 LightGBM + Hybrid RAG + embedded MCP seed)
PYTHONPATH=services/orchestrator:services/mcp_ledger uvicorn app.main:app --reload --port 8000

# 3. Run React 19 Mission-Control Workbench
cd frontend && npm ci && npm run dev
```

### Option C — Run All Tests, Lints & CI Evaluation Gates
```bash
ruff check services tests evals
pytest -q
python services/orchestrator/app/rag/eval_rag.py
python evals/run_ci_evals.py
cd frontend && npm run build
```

---

## Everything Claude Code (ECC) Engineering Harness

ClearGuard AI was engineered end-to-end using a full repository-scoped **Everything Claude Code (`affaan-m/ECC`)** agent harness installed in [`.agents/`](./.agents/) and documented in [`AGENTS.md`](./AGENTS.md):
- **5 Rule Packs** (`common`, `python`, `react`, `typescript`, `web`), **38 ECC Skills**, and **16 Specialist Agent Specs**.
- **Fail-Closed Lifecycle Hooks** (`.agents/hooks/pre-guardrails.js`, `post-quality-audit.js`, `session-context.js`) blocking accidental secret leaks (`sk-proj-`, `gsk_`, DSNs), `--no-verify`, and malformed hook payloads.
- **Independent Multi-Phase ECC Audits Executed & Remediated:** `ecc-database-reviewer`, `ecc-mle-reviewer`, `ecc-security-reviewer`, `ecc-fastapi-reviewer`, `ecc-rag-reviewer`, `ecc-agent-auditor`, and `ecc-react-reviewer`.
- **Architecture Decision Records & Research Foundation:**
  - See [`docs/adr/001-stage1-ml-scorer.md`](./docs/adr/001-stage1-ml-scorer.md) for the Stage-1 ML ADR.
  - See [`docs/RESEARCH_JUSTIFICATION.md`](./docs/RESEARCH_JUSTIFICATION.md) for the full 21-reference peer-reviewed literature & standards justification backing every stack layer (LightGBM & TreeSHAP — Ke et al. NeurIPS 2017, Grinsztajn et al. NeurIPS 2022, Lundberg et al. *Nature Machine Intelligence* 2020, Dal Pozzolo et al. IEEE TNNLS 2018; Hybrid RAG — Lewis et al. 2020, Robertson & Zaragoza 2009, Malkov & Yashunin 2020, Cormack et al. SIGIR 2009, RAGAS EACL 2024; Adaptive Routing — FrugalGPT & RouteLLM; Agent & Prompt-Injection Security — Greshake et al. ACM AISec 2023, Boucher et al. IEEE S&P 2022, OWASP LLM01/LLM06:2025, NIST AI 600-1, FinCEN `31 CFR § 1020.320`, MCP Streamable HTTP, W3C WCAG 2.2, and OpenTelemetry).
