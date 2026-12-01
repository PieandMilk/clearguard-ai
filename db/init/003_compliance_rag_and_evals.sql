-- 003_compliance_rag_and_evals.sql
-- Hybrid Compliance SOP RAG (pgvector HNSW + PostgreSQL tsvector GIN),
-- Eval Run Telemetry, and Strict Least-Privilege Table/Column Grants.

CREATE TABLE IF NOT EXISTS compliance_policy_chunks (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    policy_code         text NOT NULL,
    section_ref         text NOT NULL,
    title               text NOT NULL,
    -- Canonical typology tags aligned 1:1 with investigation_cases.suspected_typology
    typology_tag        text NOT NULL
                            CHECK (typology_tag IN (
                                'aml_structuring',
                                'card_velocity',
                                'ato_wire',
                                'prompt_injection_memo',
                                'general_clearing'
                            )),
    content             text NOT NULL,
    content_tsv         tsvector GENERATED ALWAYS AS (
                            setweight(to_tsvector('english', coalesce(policy_code, '')), 'A') ||
                            setweight(to_tsvector('english', coalesce(section_ref, '')), 'A') ||
                            setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                            setweight(to_tsvector('english', coalesce(content, '')), 'B')
                        ) STORED,
    embedding           vector(384),
    metadata            jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at          timestamptz NOT NULL DEFAULT now(),
    UNIQUE (policy_code, section_ref)
);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_tsv
    ON compliance_policy_chunks USING gin (content_tsv);
CREATE INDEX IF NOT EXISTS idx_policy_chunks_typology
    ON compliance_policy_chunks (typology_tag);
CREATE INDEX IF NOT EXISTS idx_policy_chunks_embedding_hnsw
    ON compliance_policy_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE embedding IS NOT NULL;

CREATE TABLE IF NOT EXISTS eval_runs (
    id                      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_ref                 text NOT NULL UNIQUE,
    suite_name              text NOT NULL,
    git_sha                 text NOT NULL DEFAULT 'local',
    model_routing_profile   text NOT NULL,
    total_cases             integer NOT NULL CHECK (total_cases > 0),
    passed_cases            integer NOT NULL CHECK (passed_cases >= 0 AND passed_cases <= total_cases),
    tool_accuracy           numeric(5, 4) NOT NULL CHECK (tool_accuracy >= 0 AND tool_accuracy <= 1),
    citation_faithfulness   numeric(5, 4) NOT NULL CHECK (citation_faithfulness >= 0 AND citation_faithfulness <= 1),
    injection_block_rate    numeric(5, 4) NOT NULL CHECK (injection_block_rate >= 0 AND injection_block_rate <= 1),
    slm_offload_rate        numeric(5, 4) NOT NULL CHECK (slm_offload_rate >= 0 AND slm_offload_rate <= 1),
    p95_latency_ms          integer NOT NULL CHECK (p95_latency_ms >= 0),
    cost_savings_pct        numeric(7, 2) NOT NULL DEFAULT 0 CHECK (cost_savings_pct <= 100),
    details_json            jsonb NOT NULL DEFAULT '{}'::jsonb,
    executed_at             timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_suite_executed
    ON eval_runs (suite_name, executed_at DESC);

-- ============================================================================
-- Least-Privilege Role Grants (ECC database-reviewer & security-reviewer)
-- ============================================================================

-- 1. clearguard_mcp_ro: strictly SELECT-only for MCP investigation tools
GRANT SELECT ON
    accounts,
    device_fingerprints,
    clearing_transactions,
    compliance_policy_chunks,
    investigation_cases,
    staged_ledger_actions
TO clearguard_mcp_ro;

-- 2. clearguard_mcp_stager: narrow INSERT-only role for MCP staged action & audit logging
GRANT SELECT, INSERT ON staged_ledger_actions TO clearguard_mcp_stager;
GRANT INSERT ON mcp_audit_logs TO clearguard_mcp_stager;
GRANT USAGE, SELECT ON SEQUENCE staged_ledger_actions_id_seq, mcp_audit_logs_id_seq
    TO clearguard_mcp_stager;

-- 3. clearguard_app: orchestrator & HITL executor
--    * Append-only on mcp_audit_logs and eval_runs (no UPDATE tampering!)
--    * Read-only on compliance_policy_chunks (corpus managed via admin/migration role!)
--    * Column-scoped UPDATE on accounts & clearing_transactions (protects immutable ledger fields!)
GRANT SELECT ON compliance_policy_chunks TO clearguard_app;
GRANT SELECT, INSERT ON mcp_audit_logs, eval_runs TO clearguard_app;
GRANT SELECT, INSERT, UPDATE ON investigation_cases, staged_ledger_actions, device_fingerprints
    TO clearguard_app;

GRANT SELECT, INSERT ON accounts, clearing_transactions TO clearguard_app;
GRANT UPDATE (account_status, updated_at) ON accounts TO clearguard_app;
GRANT UPDATE (
    settlement_status,
    ml_risk_score,
    ml_model_version,
    shap_top_drivers,
    prompt_injection_flag
) ON clearing_transactions TO clearguard_app;

GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO clearguard_app;
