# ClearGuard AI — ECC Engineering Operating Guide

This repository uses the **Everything Claude Code (`affaan-m/ECC`)** harness adapted natively for Antigravity in `.agents/`.

## Installed ECC Capabilities
- **Rules (`.agents/rules/`):** `common/`, `python/`, `react/`, `typescript/`, `web/`
- **Skills (`.agents/skills/`):** 38 official ECC skills spanning FastAPI, Python, PostgreSQL/pgvector, Docker, MCP Server Patterns, Agent Architecture/Evals/Security, RAG, MLE Workflow, React/TypeScript, TDD, and Verification Loop.
- **Specialized Agents (`.agents/agents/`):** `planner`, `architect`, `tdd-guide`, `fastapi-reviewer`, `python-reviewer`, `database-reviewer`, `mle-reviewer`, `rag-pipeline-reviewer`, `agent-evaluator`, `security-reviewer`, `react-reviewer`, `typescript-reviewer`, `code-reviewer`, `silent-failure-hunter`, `build-error-resolver`, `doc-updater`.
- **Lifecycle Hooks (`.agents/hooks.json`):** Pre-tool secret/config/command guardrails, post-tool observation audit log, and session-start context injection.

## Non-Negotiable Engineering Standards (ECC)
1. **TDD First:** Write failing unit/integration tests before implementing core business logic (`tdd-workflow`). Target >=80% coverage on domain modules.
2. **Immutability & Strict Typing:** Use Pydantic v2 (`frozen=True` where appropriate), Python 3.12 type annotations, and TypeScript `strict: true` with zero `any`.
3. **Database & MCP Security:** Always use parameterized SQL (`psycopg` / SQLAlchemy), separate read-only MCP investigation tools from staged write actions, log every MCP invocation to `mcp_audit_logs`, and treat transaction memos as untrusted adversarial input.
4. **Resilience & Observability:** Every LLM/external call must have explicit timeouts, structured OpenTelemetry tracing, and graceful fallback (Dual-Mode Deterministic Replay when cloud quotas are absent).
5. **Small Cohesive Files:** Keep modules focused (<400 lines target, <800 max) with clean layered separation (`api/`, `services/`, `ml/`, `mcp/`, `agents/`, `rag/`, `db/`).
6. **Mandatory Verification Loop:** Before marking any milestone complete, run lint/type checks, pytest suite, security/secret scan, and verify Docker Compose health.
