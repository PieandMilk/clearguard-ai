#!/usr/bin/env bash
set -euo pipefail

# 001_extensions_and_roles.sh
# Fails closed if required database role passwords are unset, then provisions
# extensions and least-privilege roles via parameterized psql variables.

: "${POSTGRES_APP_PASSWORD:?POSTGRES_APP_PASSWORD must be set}"
: "${POSTGRES_RO_PASSWORD:?POSTGRES_RO_PASSWORD must be set}"
: "${POSTGRES_STAGER_PASSWORD:?POSTGRES_STAGER_PASSWORD must be set}"

psql -v ON_ERROR_STOP=1 \
     --username "$POSTGRES_USER" \
     --dbname "$POSTGRES_DB" \
     -v app_pw="$POSTGRES_APP_PASSWORD" \
     -v ro_pw="$POSTGRES_RO_PASSWORD" \
     -v stager_pw="$POSTGRES_STAGER_PASSWORD" <<'EOSQL'
CREATE EXTENSION IF NOT EXISTS vector;

-- Revoke all default public schema privileges (ECC postgres-patterns)
REVOKE ALL ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON DATABASE current_database() FROM PUBLIC;

SELECT format(
    'CREATE ROLE clearguard_app LOGIN PASSWORD %L NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS CONNECTION LIMIT 40',
    :'app_pw'
) WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'clearguard_app')
\gexec

SELECT format(
    'CREATE ROLE clearguard_mcp_ro LOGIN PASSWORD %L NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS CONNECTION LIMIT 30',
    :'ro_pw'
) WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'clearguard_mcp_ro')
\gexec

SELECT format(
    'CREATE ROLE clearguard_mcp_stager LOGIN PASSWORD %L NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS CONNECTION LIMIT 15',
    :'stager_pw'
) WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'clearguard_mcp_stager')
\gexec

-- Defense-in-depth read-only & statement timeout guardrails
ALTER ROLE clearguard_mcp_ro SET default_transaction_read_only = on;
ALTER ROLE clearguard_mcp_ro SET statement_timeout = '15s';
ALTER ROLE clearguard_mcp_ro SET idle_in_transaction_session_timeout = '15s';

ALTER ROLE clearguard_mcp_stager SET statement_timeout = '15s';
ALTER ROLE clearguard_mcp_stager SET idle_in_transaction_session_timeout = '15s';

ALTER ROLE clearguard_app SET statement_timeout = '30s';
ALTER ROLE clearguard_app SET idle_in_transaction_session_timeout = '30s';

GRANT USAGE ON SCHEMA public TO clearguard_app, clearguard_mcp_ro, clearguard_mcp_stager;
EOSQL
