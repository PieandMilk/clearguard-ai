FROM python:3.12.8-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN groupadd --gid 1001 appgroup \
    && useradd --uid 1001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

COPY services/mcp_ledger/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Keep code root-owned and read-only for the non-root runtime user
COPY --chown=root:appgroup services/mcp_ledger/mcp_ledger ./mcp_ledger
RUN chmod -R a-w,g+rX /app/mcp_ledger

USER appuser
EXPOSE 8010

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=3)" || exit 1

CMD ["python", "-m", "mcp_ledger.server"]
