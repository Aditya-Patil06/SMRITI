# Project SMRITI — Operations Runbook

This guide covers containerized deployment, explicit database migrations, health probes, and backup/restore procedures for SMRITI's dedicated read-only Actions API (`smriti.actions_app:app`).

---

## 1. Exposure Boundaries

| Component | Entrypoint | Intended Deployment |
| --- | --- | --- |
| Read-only Actions API | `smriti.actions_app:app` | Containerized remote-ready API (behind TLS-terminating reverse proxy). Authenticated via DB-backed `api_credentials` (`smk_...`) or explicit read-only legacy fallback. |
| Full Memory Core API | `smriti.api:app` | **Local-only.** Unauthenticated; must **never** be exposed through Docker or publicly. |
| MCP Server | `smriti.mcp_server` | **Local stdio transport only.** |

---

## 2. Container Architecture

- **Base image:** `python:3.11-slim` (multi-stage build).
- **Dependencies:** Core runtime + `pgvector` + `psycopg[binary]` + `sentence-transformers` with **CPU-only PyTorch** (`torch==<pinned>+cpu`). Zero CUDA, NVIDIA, Triton, dev, or MCP packages are included.
- **Process user:** Non-root user `smriti` (UID/GID `10001`, shell `/usr/sbin/nologin`).
- **Port:** Container Uvicorn binds `0.0.0.0:8001`; `docker-compose.yml` publishes `127.0.0.1:8001:8001` so accidental LAN/public exposure does not occur without an explicit reverse proxy.
- **Isolation:** Local `smriti.db`, `storage/`, `.env`, tests, and frontend files are excluded via `.dockerignore` and never mounted into Compose containers.
- **Embedding cache:** Named volume `hf_cache` persists Hugging Face model weights at `/home/smriti/.cache/huggingface`.

### First-Time Docker Compose Setup

1. Copy `.env.example` to `.env` and replace every placeholder with strong random values:
   - `POSTGRES_PASSWORD` (required)
   - `SMRITI_SECRET_KEY` (required non-default value when `SMRITI_ENV=production`)
   - For DB-backed multi-user auth (recommended), leave `SMRITI_ACTIONS_API_KEY` and `SMRITI_ACTIONS_USER_ID` unset (they are omitted from `docker-compose.yml` by default so legacy fallback mode is not triggered).
2. Start PostgreSQL first and wait until healthy:
   ```bash
   docker compose up -d postgres
   ```
3. Run explicit Alembic migrations (see Section 4 below).
4. Start the Actions API container:
   ```bash
   docker compose up -d --build actions
   ```

> **Important:** The container does **not** run Alembic migrations automatically at startup. Starting `actions` before migrating an empty database causes startup validation to fail closed.

---

## 3. Health Probes

Both health endpoints are **unauthenticated** and **excluded from `/actions/openapi.json`**. The exported OpenAPI schema continues to expose only the four approved read-only GET endpoints (`/actions/workspaces`, `/actions/projects`, `/actions/search`, `/actions/context`).

| Endpoint | Purpose | Healthy Response | Failure Response |
| --- | --- | --- | --- |
| `GET /health/live` | Liveness probe (process responsiveness only; zero DB access) | `200 {"status": "alive"}` | Non-200 / unreachable |
| `GET /health/ready` | Readiness probe (`SELECT 1` + checks `users`, `workspaces`, `projects`, `memories`, `api_credentials` exist) | `200 {"status": "ready"}` | `503 {"status": "not_ready", "reason": "schema_not_initialized"}` or `503 {"status": "not_ready", "reason": "database_unavailable"}` |

Readiness responses intentionally omit table names, connection strings, SQL error text, credentials, and stack traces.

---

## 4. Explicit Database Migration Workflow

Migrations are **always** explicit operator actions. Never execute migrations automatically inside application startup code, and never migrate your local development `smriti.db` as a production database.

### 1. Inspect current revision and history
```bash
docker compose run --rm actions alembic current
docker compose run --rm actions alembic history --verbose
```

### 2. Enable `pgvector` (first-time database initialization)
```bash
docker compose exec postgres psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### 3. Upgrade schema
```bash
docker compose run --rm actions alembic upgrade head
```

### 4. Verify resulting schema & readiness
```bash
docker compose run --rm actions alembic current
docker compose exec postgres psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "\dt"
docker compose exec postgres psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "SELECT extversion FROM pg_extension WHERE extname = 'vector';"
curl -fsS http://127.0.0.1:8001/health/ready
```

### 5. Handling migration failures safely
- Stop rolling out new application containers immediately.
- Take a verified PostgreSQL backup **before** every production upgrade so recovery is deterministic.
- Inspect the failing revision with `alembic current` and database logs (without printing credentials).
- For reversible migrations, roll back to the previous revision in an isolated window:
  ```bash
  docker compose run --rm actions alembic downgrade <previous_revision>
  ```
- If a migration failed mid-way or corrupted data, restore from the pre-migration `pg_dump` backup into a fresh database rather than forcing manual schema edits.

---

## 5. Backup & Restore Strategy

No backup helper scripts are bundled in the repository; operators should run these standard database-native tools from their scheduler or operations environment.

### PostgreSQL Backup (`pg_dump`)

Use PostgreSQL custom format (`--format=custom`) to capture schema, data, `pgvector` embeddings, `api_credentials`, and `audit_logs` in a compressed, checksum-capable archive compatible with selective `pg_restore`:

```bash
# Set PGPASSWORD securely (or use ~/.pgpass / IAM auth); never pass passwords on CLI args.
BACKUP_FILE="smriti_pg_$(date -u +%Y%m%dT%H%M%SZ).dump"
test ! -e "$BACKUP_FILE"  # refuse to overwrite an existing archive

pg_dump \
  --format=custom \
  --no-owner \
  --no-acl \
  --host="$DB_HOST" \
  --port="${DB_PORT:-5432}" \
  --username="$POSTGRES_USER" \
  --dbname="$POSTGRES_DB" \
  --file="$BACKUP_FILE"
```

### PostgreSQL Restore (`pg_restore`) & Validation

Always test restores against a **separate disposable database** before relying on a backup for recovery:

```bash
createdb --host="$RESTORE_HOST" --username="$RESTORE_USER" "$RESTORE_DB"
psql --host="$RESTORE_HOST" --username="$RESTORE_USER" -d "$RESTORE_DB" -c "CREATE EXTENSION IF NOT EXISTS vector;"

pg_restore \
  --clean \
  --if-exists \
  --no-owner \
  --no-acl \
  --host="$RESTORE_HOST" \
  --username="$RESTORE_USER" \
  --dbname="$RESTORE_DB" \
  "$BACKUP_FILE"
```

Post-restore validation checklist:
1. Verify migration revision: `alembic current` matches expected head (`e9c2b5d8f1a4`).
2. Verify `pgvector` extension and partial HNSW indexes exist (`\di+ embedding_metadata*`).
3. Verify row counts for `users`, `workspaces`, `projects`, `memories`, `relationship_edges`, `embedding_metadata`, `api_credentials`, `audit_logs`, `workspace_shares`, `workspace_share_items`, and `workspace_share_edges`.
4. Confirm `GET /health/ready` returns `200 {"status": "ready"}` against the restored database.

### Complete Alembic Migration Sequence
`84f31e60a4d2` (initial schema) → `c2b49b035a68` (phase 2 intelligent memory) → `5032740e5b4c` (phase 3 embeddings) → `9f4c2e1b7a3d` (Stage 2 PG hardening, indexes, `relationship_edges.workspace_id`) → `b7e1d4a9c2f0` (Stage 2 `api_credentials` & audit columns) → `d4a8f1c3e9b2` (Stage 3 temporal validity columns on `memories`) → `e9c2b5d8f1a4` (Stage 3 `workspace_shares`, `workspace_share_items`, `workspace_share_edges`).

Rollback example (reversible, run inside an isolated maintenance window after backup):
```bash
alembic downgrade d4a8f1c3e9b2   # removes Stage 3 workspace sharing tables only
alembic upgrade e9c2b5d8f1a4     # re-apply head
```

---

## 5.5. Operator-Invoked Embedding Migration (`smriti/embedding_migrate.py`)

Embedding migrations are **never** run automatically at startup or during requests. Existing rows in `embedding_metadata` are never modified or deleted; new rows coexist under `(memory_id, model_name, model_version, content_hash)`.

1. **Dry-run (plan only, zero writes):**
   ```bash
   python -m smriti.embedding_migrate --provider local --model all-MiniLM-L6-v2 --batch-size 32 --dry-run
   ```
2. **Execute with resumable checkpoint (optionally scoped to one workspace):**
   ```bash
   python -m smriti.embedding_migrate \
     --provider local \
     --model all-MiniLM-L6-v2 \
     --batch-size 32 \
     --workspace-id ws-engineering \
     --checkpoint ./tmp_embed_migration.json
   ```
3. **Resume after interruption:** Re-run the exact same command (resume is enabled by default; pass `--no-resume` only to force re-checking non-checkpointed items).
4. **Override database URL explicitly (avoid exposing passwords on CLI history; prefer `SMRITI_DATABASE_URL` env var):**
   ```bash
   python -m smriti.embedding_migrate --provider local --model all-MiniLM-L6-v2 --database-url "$SMRITI_DATABASE_URL"
   ```
5. **CLI exit code:** `0` when `failed == 0`, `1` when one or more items failed (healthy batches remain committed and failures are listed in the JSON report).

Available CLI flags (matching `smriti/embedding_migrate.py`): `--provider {local,mock}` (required), `--model`, `--dimension` (mock only), `--batch-size` (default `32`), `--workspace-id`, `--dry-run`, `--no-resume`, `--checkpoint`, `--database-url`.

---

## 5.6. Troubleshooting

| Symptom | Likely Cause | Safe Resolution |
| --- | --- | --- |
| `GET /health/ready` returns `503 schema_not_initialized` | Missing required table (`users`, `workspaces`, `projects`, `memories`, or `api_credentials`) | Run `alembic upgrade head` explicitly against the target database. |
| `GET /health/ready` returns `503 database_unavailable` | DB unreachable, bad credentials, or `SMRITI_DB_CONNECT_TIMEOUT` exceeded | Verify PostgreSQL status, network rules, and `SMRITI_DATABASE_URL` (never print secret values). |
| Actions returns `403` when `include_shared=true` | Caller token lacks `read_shared` scope (or uses legacy env token) | Issue a DB-backed `smk_...` credential with `scopes=("read", "read_shared")`. |
| MCP fails with `read_shared` error | `SMRITI_MCP_API_KEY` is unset or lacks `read_shared` | Configure `SMRITI_MCP_API_KEY` with a `smk_...` token granted `read_shared`; local single-user mode intentionally fails closed for shared access. |
| Actions returns `503 Memory search cache is currently unavailable` | Corrupted/incompatible `storage/vectors.json` on JSON-backed SQLite mode | Inspect/rebuild JSON vector cache offline (`smriti.mcp_server --rebuild-indices`) or migrate to PostgreSQL + `pgvector`. |
| Cold container startup takes ~25–30s | First download of `all-MiniLM-L6-v2` (~88 MB) into `hf_cache` | Persist the `hf_cache` volume; warm/offline startups (`HF_HUB_OFFLINE=1`) complete in ~7–12s. |

---

### Encryption, Off-Host Storage & Retention

- **Encryption:** Encrypt backup archives at rest immediately after creation (e.g., `age`, `gpg`, or cloud KMS-managed object storage SSE). Never store plaintext backups on shared filesystems or in Git.
- **Off-host storage:** Store backups in a separate failure domain / cloud account / region from the primary PostgreSQL host so host loss or accidental volume deletion cannot destroy backups.
- **Retention:** Recommended baseline:
  - Daily backups retained for **7–14 days**.
  - Weekly backups retained for **4–8 weeks**.
  - Monthly backups retained for **12 months**.
- **Restore drills:** Execute a disposable restore validation at least monthly (and before every major migration).

### SQLite Safe Backup (Local Development Only)

Never copy a live SQLite database file with `cp` while a process may be writing to it. Use SQLite's online backup API instead (run only on the database you intend to back up):

```python
import pathlib, sqlite3

src_path = pathlib.Path("/path/to/source.db")
dst_path = pathlib.Path("/path/to/backup.db")
if dst_path.exists():
    raise FileExistsError(f"Refusing to overwrite existing backup: {dst_path}")

with sqlite3.connect(f"file:{src_path}?mode=ro", uri=True) as src, sqlite3.connect(dst_path) as dst:
    src.backup(dst)
```

Verify the backup copy with:
```bash
sqlite3 /path/to/backup.db "PRAGMA integrity_check;"
```

---

## 6. Operational Security Reminders

- Terminate TLS at a reverse proxy (Caddy, Nginx, cloud ALB/Ingress) before exposing `actions` remotely; never send `Bearer smk_...` tokens over plaintext HTTP.
- Set `SMRITI_ENV=production`, `SMRITI_DEBUG=false`, and a strong random `SMRITI_SECRET_KEY`.
- Leave `SMRITI_AUDIT_READ_ACCESS=false` unless DB-persisted read-access auditing is explicitly required (enabling it causes successful GET requests to write to `audit_logs`).
- Issue least-privilege, workspace/project-scoped credentials via `smriti.auth.create_credential()` and revoke immediately via `smriti.auth.revoke_credential()`.
- Grant `read_shared` **only** to credentials that explicitly require cross-workspace shared memory access; existing `read`-only and legacy env tokens cannot access shared memories.
- For MCP stdio mode, leave `SMRITI_MCP_API_KEY` commented out when using single-user `SMRITI_MCP_USER_ID` mode (shared-memory tools fail closed), or set `SMRITI_MCP_API_KEY` to a scoped `smk_...` credential (never falls back to `SMRITI_MCP_USER_ID`).
- Note that `_FailureAuditRateLimiter` is process-local; deploy edge/gateway rate limiting when running multiple replicas.
