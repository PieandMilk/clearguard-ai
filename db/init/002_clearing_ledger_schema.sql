-- 002_clearing_ledger_schema.sql
-- Hardened Fintech Clearing, Device/Geo Telemetry, Investigation Cases,
-- Staged HITL Actions, and Immutable MCP Audit Logs (ECC database-reviewer verified).

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS trigger
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at := now();
    RETURN NEW;
END;
$$;

CREATE TABLE IF NOT EXISTS accounts (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    account_number      text NOT NULL UNIQUE,
    holder_name         text NOT NULL,
    kyc_tier            text NOT NULL CHECK (kyc_tier IN ('standard', 'enhanced', 'institutional')),
    account_status      text NOT NULL DEFAULT 'active'
                            CHECK (account_status IN ('active', 'restricted', 'frozen', 'closed')),
    home_country        text NOT NULL,
    home_city           text NOT NULL,
    home_lat            numeric(9, 6) NOT NULL CHECK (home_lat BETWEEN -90 AND 90),
    home_lon            numeric(9, 6) NOT NULL CHECK (home_lon BETWEEN -180 AND 180),
    avg_daily_volume    numeric(14, 2) NOT NULL CHECK (avg_daily_volume >= 0),
    avg_tx_amount       numeric(14, 2) NOT NULL CHECK (avg_tx_amount >= 0),
    opened_at           timestamptz NOT NULL DEFAULT now(),
    updated_at          timestamptz NOT NULL DEFAULT now()
);

-- Partial index: only non-active accounts need fast lookup (avoids indexing ~98% 'active' rows)
CREATE INDEX IF NOT EXISTS idx_accounts_non_active_status
    ON accounts (account_status)
    WHERE account_status <> 'active';
CREATE INDEX IF NOT EXISTS idx_accounts_home_country ON accounts (home_country);

CREATE TRIGGER trg_accounts_updated_at
    BEFORE UPDATE ON accounts
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE IF NOT EXISTS device_fingerprints (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    account_id          bigint NOT NULL REFERENCES accounts (id) ON DELETE CASCADE,
    device_hash         text NOT NULL,
    user_agent          text NOT NULL,
    ip_address          inet NOT NULL,
    geo_country         text NOT NULL,
    geo_city            text NOT NULL,
    geo_lat             numeric(9, 6) NOT NULL CHECK (geo_lat BETWEEN -90 AND 90),
    geo_lon             numeric(9, 6) NOT NULL CHECK (geo_lon BETWEEN -180 AND 180),
    is_trusted          boolean NOT NULL DEFAULT false,
    first_seen_at       timestamptz NOT NULL DEFAULT now(),
    last_seen_at        timestamptz NOT NULL DEFAULT now(),
    CHECK (last_seen_at >= first_seen_at),
    UNIQUE (account_id, device_hash)
);

CREATE INDEX IF NOT EXISTS idx_device_fingerprints_account_last_seen
    ON device_fingerprints (account_id, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_device_fingerprints_device_hash
    ON device_fingerprints (device_hash);

CREATE TABLE IF NOT EXISTS clearing_transactions (
    id                      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    external_tx_id          text NOT NULL UNIQUE,
    account_id              bigint NOT NULL REFERENCES accounts (id) ON DELETE RESTRICT,
    counterparty_account_id bigint REFERENCES accounts (id) ON DELETE RESTRICT,
    counterparty_name       text NOT NULL,
    channel                 text NOT NULL
                                CHECK (channel IN ('card_cnp', 'card_present', 'ach', 'wire', 'p2p')),
    direction               text NOT NULL CHECK (direction IN ('debit', 'credit')),
    amount                  numeric(14, 2) NOT NULL CHECK (amount > 0),
    currency                text NOT NULL DEFAULT 'USD' CHECK (currency ~ '^[A-Z]{3}$'),
    merchant_category       text NOT NULL,
    device_hash             text NOT NULL,
    ip_address              inet NOT NULL,
    tx_country              text NOT NULL,
    tx_lat                  numeric(9, 6) NOT NULL CHECK (tx_lat BETWEEN -90 AND 90),
    tx_lon                  numeric(9, 6) NOT NULL CHECK (tx_lon BETWEEN -180 AND 180),
    beneficiary_changed_24h boolean NOT NULL DEFAULT false,
    -- Untrusted user/wire text: MUST be sanitized/delimited before LLM consumption
    memo_raw                text NOT NULL DEFAULT '',
    settlement_status       text NOT NULL DEFAULT 'pending'
                                CHECK (settlement_status IN ('pending', 'cleared', 'held', 'blocked', 'reversed')),
    ml_risk_score           numeric(6, 5) CHECK (ml_risk_score >= 0 AND ml_risk_score <= 1),
    ml_model_version        text,
    shap_top_drivers        jsonb NOT NULL DEFAULT '[]'::jsonb,
    prompt_injection_flag   boolean NOT NULL DEFAULT false,
    occurred_at             timestamptz NOT NULL DEFAULT now(),
    created_at              timestamptz NOT NULL DEFAULT now(),
    -- Enables composite FK integrity on downstream cases and staged actions
    UNIQUE (id, account_id)
);

CREATE INDEX IF NOT EXISTS idx_clearing_tx_account_occurred
    ON clearing_transactions (account_id, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_clearing_tx_counterparty_occurred
    ON clearing_transactions (counterparty_account_id, occurred_at DESC)
    WHERE counterparty_account_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_clearing_tx_status_occurred
    ON clearing_transactions (settlement_status, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_clearing_tx_high_risk
    ON clearing_transactions (occurred_at DESC, ml_risk_score DESC)
    WHERE ml_risk_score >= 0.45;
CREATE INDEX IF NOT EXISTS idx_clearing_tx_device_hash
    ON clearing_transactions (device_hash, occurred_at DESC);
CREATE INDEX IF NOT EXISTS idx_clearing_tx_occurred_brin
    ON clearing_transactions USING brin (occurred_at);

CREATE TABLE IF NOT EXISTS investigation_cases (
    id                      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    case_ref                text NOT NULL UNIQUE,
    transaction_id          bigint NOT NULL,
    account_id              bigint NOT NULL REFERENCES accounts (id) ON DELETE RESTRICT,
    langgraph_thread_id     text NOT NULL UNIQUE,
    routing_tier            text NOT NULL
                                CHECK (routing_tier IN ('auto_clear', 'local_slm', 'frontier_llm', 'replay_fallback')),
    assigned_model          text NOT NULL,
    case_status             text NOT NULL DEFAULT 'open'
                                CHECK (case_status IN ('open', 'investigating', 'pending_approval', 'resolved', 'dismissed', 'failed')),
    suspected_typology      text NOT NULL DEFAULT 'unknown'
                                CHECK (suspected_typology IN ('none', 'card_velocity', 'aml_structuring', 'ato_wire', 'prompt_injection_memo', 'unknown')),
    verdict                 text CHECK (verdict IN ('legitimate', 'suspicious_hold', 'confirmed_fraud', 'sar_required')),
    confidence_score        numeric(5, 4) CHECK (confidence_score >= 0 AND confidence_score <= 1),
    sar_draft_json          jsonb NOT NULL DEFAULT '{}'::jsonb,
    policy_citations        jsonb NOT NULL DEFAULT '[]'::jsonb,
    trace_summary           jsonb NOT NULL DEFAULT '{}'::jsonb,
    total_tokens            bigint NOT NULL DEFAULT 0 CHECK (total_tokens >= 0),
    estimated_cost_usd      numeric(10, 6) NOT NULL DEFAULT 0 CHECK (estimated_cost_usd >= 0),
    latency_ms              integer NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    created_at              timestamptz NOT NULL DEFAULT now(),
    updated_at              timestamptz NOT NULL DEFAULT now(),
    UNIQUE (id, account_id),
    FOREIGN KEY (transaction_id, account_id)
        REFERENCES clearing_transactions (id, account_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_cases_transaction_id ON investigation_cases (transaction_id);
CREATE INDEX IF NOT EXISTS idx_cases_account_created ON investigation_cases (account_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_cases_status_created ON investigation_cases (case_status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_cases_pending_approval
    ON investigation_cases (created_at ASC)
    WHERE case_status = 'pending_approval';

CREATE TRIGGER trg_investigation_cases_updated_at
    BEFORE UPDATE ON investigation_cases
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE IF NOT EXISTS staged_ledger_actions (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    case_id             bigint NOT NULL,
    account_id          bigint NOT NULL REFERENCES accounts (id) ON DELETE RESTRICT,
    transaction_id      bigint,
    action_type         text NOT NULL
                            CHECK (action_type IN ('hold_wire', 'freeze_account', 'file_sar', 'release_hold')),
    action_payload      jsonb NOT NULL DEFAULT '{}'::jsonb,
    rationale           text NOT NULL,
    approval_status     text NOT NULL DEFAULT 'pending_approval'
                            CHECK (approval_status IN ('pending_approval', 'approved', 'rejected', 'executed')),
    reviewed_by         text,
    review_notes        text,
    created_at          timestamptz NOT NULL DEFAULT now(),
    reviewed_at         timestamptz,
    executed_at         timestamptz,
    -- Preserve financial audit trail: never cascade-delete staged actions
    FOREIGN KEY (case_id, account_id)
        REFERENCES investigation_cases (id, account_id) ON DELETE RESTRICT,
    FOREIGN KEY (transaction_id, account_id)
        REFERENCES clearing_transactions (id, account_id) ON DELETE RESTRICT,
    -- Enforce HITL approval & execution invariants at the DB layer
    CHECK (
        approval_status = 'pending_approval'
        OR (reviewed_by IS NOT NULL AND reviewed_at IS NOT NULL)
    ),
    CHECK (
        approval_status <> 'executed'
        OR (executed_at IS NOT NULL AND reviewed_at IS NOT NULL AND executed_at >= reviewed_at)
    )
);

CREATE INDEX IF NOT EXISTS idx_staged_actions_case_id ON staged_ledger_actions (case_id);
CREATE INDEX IF NOT EXISTS idx_staged_actions_account_id ON staged_ledger_actions (account_id);
CREATE INDEX IF NOT EXISTS idx_staged_actions_transaction_id
    ON staged_ledger_actions (transaction_id)
    WHERE transaction_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_staged_actions_pending
    ON staged_ledger_actions (created_at ASC)
    WHERE approval_status = 'pending_approval';
-- Idempotency guard against duplicate pending HITL actions during LangGraph retries
CREATE UNIQUE INDEX IF NOT EXISTS uq_staged_actions_pending_case_type
    ON staged_ledger_actions (case_id, action_type)
    WHERE approval_status = 'pending_approval';

CREATE TABLE IF NOT EXISTS mcp_audit_logs (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    thread_id           text NOT NULL,
    tool_name           text NOT NULL,
    access_mode         text NOT NULL CHECK (access_mode IN ('read_only', 'staged_write')),
    caller_role         text NOT NULL,
    arguments_json      jsonb NOT NULL DEFAULT '{}'::jsonb,
    result_summary      text NOT NULL,
    sanitization_events integer NOT NULL DEFAULT 0 CHECK (sanitization_events >= 0),
    duration_ms         integer NOT NULL CHECK (duration_ms >= 0),
    succeeded           boolean NOT NULL DEFAULT true,
    error_code          text,
    invoked_at          timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_mcp_audit_thread_invoked ON mcp_audit_logs (thread_id, invoked_at DESC);
CREATE INDEX IF NOT EXISTS idx_mcp_audit_tool_invoked ON mcp_audit_logs (tool_name, invoked_at DESC);
CREATE INDEX IF NOT EXISTS idx_mcp_audit_invoked_brin ON mcp_audit_logs USING brin (invoked_at);
