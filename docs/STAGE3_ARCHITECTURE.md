# SMRITI Stage 3 — Architecture, Security & Developer Guide

This document describes the Stage 3 architecture, security boundaries, configuration reference, developer usage examples, and retrieval evaluation framework.

---

## 1. Architecture Overview

Stage 3 extends SMRITI's centralized, provider-agnostic persistent memory platform without introducing Redis, Neo4j, or external sidecar services:

- **Shared Service Boundary (`smriti/memory_service.py`):** All adapters (ChatGPT Actions, MCP) delegate workspace/project checks, retrieval, context synthesis, version lookup, and authorized shared-memory reads to `MemoryService`.
- **PostgreSQL + pgvector (`smriti/vector_store.py`, `smriti/models.py`):** Uses `psycopg3` (`postgresql+psycopg://`), configurable `SMRITI_DB_CONNECT_TIMEOUT`, lazy embedding provider initialization (avoiding eager model load during Actions startup on PostgreSQL), caller-owned DB session reuse inside `PgVectorStore.search()`, and `allowed_doc_ids` filtering (`AND m.id = ANY(:allowed_doc_ids)` or `AND 1=0` when empty).
- **DB-Native Relation-Aware Graph Traversal (`smriti/graph.py`):** Bounded multi-hop traversal (`MAX_CONFIGURABLE_HOPS = 3`, `DEFAULT_GRAPH_HOPS = 1`, `DEFAULT_GRAPH_FANOUT = 50`, `MAX_GRAPH_FRONTIER = 200`, `MAX_GRAPH_RESULTS = 100`, `DEFAULT_HOP_DECAY = 0.6`). Uses PostgreSQL `WITH RECURSIVE` CTEs on PostgreSQL and bounded BFS on SQLite. `COEXISTS_WITH` is strictly workspace-scoped.
  - High weights: `HAS_SOLUTION` (`1.00`), `DEPENDS_ON` (`0.90`), `SUPPORTS` (`0.90`), `DERIVED_FROM` (`0.85`), `CONTINUES` (`0.80`).
  - Zero-weight flagged relations: `CONTRADICTS` (`0.00`), `CONFLICTS_WITH` (`0.00`), `SUPERSEDES` (`0.00`). Contradictory paths set `has_contradiction: true` without granting a supporting boost—including direct `CONTRADICTS` edges between two already-seeded candidates.
- **Temporal Memory & Freshness (`smriti/temporal.py`):** Stateless, non-destructive classification (`fresh`, `aging`, `stale`, `expired_validity`, `superseded`, `unconfirmed`) with UTC normalization and fallback order `last_confirmed_at` → `updated_at` → `created_at`. Never deletes memories automatically.
  - `constraint` / `decision` / `architecture`: `half_life_days=3650.0`, `min_decay_floor=0.95`, `aging_days=365.0`, `stale_days=1095.0`
  - `fact` / `solution` / `technology` / `concept` (and fallback): `half_life_days=180.0`, `min_decay_floor=0.75`, `aging_days=90.0`, `stale_days=180.0`
  - `status_change` / `task` / `problem`: `half_life_days=45.0`, `min_decay_floor=0.60`, `aging_days=21.0`, `stale_days=60.0`
- **Calibrated Hybrid Retrieval (`smriti/retrieval.py`):** Normalized lexical (`0.40`), vector (`0.40`), and graph (`0.20`) signals multiplied by temporal decay (`expired_validity_factor=0.70`) and status factors (`active=1.00`, `conflicting=0.90`, `review_required=0.85`, `source_unavailable=0.85`, `deprecated=0.55`, `superseded=0.50`). Ties break deterministically on `(-score, memory_id)`.
- **Embedding Migration (`smriti/embedding_migrate.py`):** Operator-invoked, batched, resumable, non-destructive blue/green migration keyed by `(memory_id, model_name, model_version, content_hash)`. Validates finite real vectors and exact dimensions.
- **Explicit Cross-Workspace Sharing (`smriti/sharing.py`):** Opt-in, owner-authorized, revocable, optionally expiring read-only allowlists stored in `workspace_shares`, `workspace_share_items`, and `workspace_share_edges`. No automatic sharing, no re-sharing of borrowed memories, and no traversal into unshared nodes.

---

## 2. Security & Privacy Boundaries

- **Workspace & Project Isolation:** Enforced across lexical SQL, vector search (`workspace_id`/`project_id` or explicit `allowed_doc_ids`), recursive CTE / BFS graph traversal, `COEXISTS_WITH` conflict checks, and `get_memory_versions()`.
- **`read_shared` Scope:** Added to `SUPPORTED_SCOPES` (`{"read", "write", "read_shared"}`). Existing `read`-only credentials and legacy env tokens (`SMRITI_ACTIONS_API_KEY`) do **not** gain implicit shared access.
- **Allowlist Enforcement:** Both endpoints of any shared `RelationshipEdge` must be explicitly published in the same share's `memory_ids`.
- **Immediate Revocation & Expiration:** `get_active_shared_index()` and `get_share_subgraph_payload()` query live database state on every call (zero caching).
- **Private Metadata Redaction:** Shared memories redact `source_workspace_id` to `None` unless `expose_source_workspace_id=True`, omit `project_id`, and `ContextEngine` skips querying `messages` and `conversations` for shared memories entirely.
- **Audit Logging:** `share_created`, `share_revoked`, rate-limited `share_access_denied`, and `authz_denied` are written to `audit_logs` with structural IDs only (never memory contents or secrets).
- **Canonical Export:** Sharing tables are excluded from canonical export bundles.

---

## 3. Adapters

### ChatGPT Actions API (`smriti.actions_app:app`)
- Remains **strictly read-only** with **exactly 4 GET routes** in `/actions/openapi.json`:
  - `GET /actions/workspaces`
  - `GET /actions/projects`
  - `GET /actions/search` (accepts optional `include_shared=false`; returns `freshness` and `metadata.score_breakdown` / `graph_path` / `has_contradiction`)
  - `GET /actions/context` (accepts optional `include_shared=false`; returns `freshness` on `relevant_memories` and `decisions`)
- `include_shared=true` requires a DB-backed `smk_...` token with `read_shared`; `read`-only and legacy env tokens receive `403` and an `authz_denied` audit row.
- No write, delete, share-management, or admin routes are exposed.

### MCP Server (`smriti.mcp_server`, stdio transport)
Exposes **7 read-only tools** delegating to `MemoryService`:
1. `list_workspaces` (existing)
2. `list_projects` (existing)
3. `search_memories` (existing + `freshness` field + optional `include_shared=false`)
4. `build_context_package` (existing + optional `include_shared=false`)
5. `get_memory_versions(memory_id, workspace_id)` (new, read-only)
6. `get_shared_memory(memory_id, workspace_id)` (new, read-only, requires `read_shared`)
7. `get_shared_subgraph(share_id, workspace_id)` (new, read-only, requires `read_shared`)

Authentication:
- If `SMRITI_MCP_API_KEY` is set, it is validated strictly as a DB-backed `smk_...` token (never falls back to `SMRITI_MCP_USER_ID`).
- If `SMRITI_MCP_API_KEY` is unset, existing single-user `SMRITI_MCP_USER_ID` mode applies to owned-workspace read tools, while shared-memory access (`include_shared=True`, `get_shared_memory`, `get_shared_subgraph`) **fails closed**.

---

## 4. Configuration Reference

| Variable | Default | Notes |
| --- | --- | --- |
| `SMRITI_DATABASE_URL` | `sqlite:///./smriti.db` | Normalized to `postgresql+psycopg://` for PostgreSQL. |
| `SMRITI_DB_CONNECT_TIMEOUT` | `10` | Seconds (`>= 1`). Applied on PostgreSQL only. |
| `SMRITI_DB_POOL_SIZE` | `5` | PostgreSQL pool size (`>= 1`). |
| `SMRITI_DB_MAX_OVERFLOW` | `10` | PostgreSQL pool overflow (`>= 0`). |
| `SMRITI_DB_POOL_TIMEOUT` | `30` | PostgreSQL checkout timeout seconds (`>= 1`). |
| `SMRITI_DB_POOL_RECYCLE` | `1800` | Seconds (`>= -1`). |
| `SMRITI_DB_POOL_PRE_PING` | `true` | Enables connection health checks. |
| `SMRITI_CORS_ORIGINS` | Dev localhost list / `[]` in prod | JSON array or comma-separated; `*` rejected when `SMRITI_ENV=production`. |
| `SMRITI_EMBEDDING_PROVIDER` | `local` | Validated strictly (`local`, `mock`; unknown values fail clearly). |
| `SMRITI_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model name. |
| `SMRITI_AUDIT_READ_ACCESS` | `false` | When `true`, persists successful GET/read events to `audit_logs`. |
| `SMRITI_MCP_USER_ID` | unset | Single-user local stdio MCP mode (commented in `.env.example`). |
| `SMRITI_MCP_API_KEY` | unset | Optional DB-backed `smk_...` credential for MCP (required for `read_shared`). |
| `SMRITI_ACTIONS_API_KEY` / `SMRITI_ACTIONS_USER_ID` | unset | Optional transitional read-only legacy fallback for Actions API. |

No automatic schema migrations, embedding migrations, or sharing operations run at application startup.

---

## 5. Developer Usage Examples

### MemoryService (Hybrid Search, Context, Versions & Shared Reads)
```python
from smriti.auth import authenticate_bearer_token
from smriti.memory_service import memory_service

ctx = authenticate_bearer_token(db, raw_token, required_scope="read")
hits = memory_service.search_memories(
    db=db,
    user_id=None,
    workspace_id="ws-target",
    query="webhook signing spec",
    limit=10,
    auth_context=ctx,
    include_shared=True,  # requires 'read_shared' scope on ctx
)
versions = memory_service.get_memory_versions(
    db=db,
    memory_id="mem-1",
    workspace_id="ws-target",
    auth_context=ctx,
)
```

### Explicit Share Lifecycle
```python
from datetime import datetime, timedelta, timezone
from smriti.sharing import create_share, revoke_share

share = create_share(
    db,
    actor_user_id="alice",
    source_workspace_id="ws-a",
    target_workspace_id="ws-b",
    label="Partner Webhook Contract",
    memory_ids=["ma-1", "ma-2"],
    edge_ids=["edge-1"],
    expires_at=datetime.now(timezone.utc) + timedelta(days=30),
    expose_source_workspace_id=False,
)
revoke_share(db, share_id=share.id, actor_user_id="alice")
```

### Custom Hybrid, Temporal & Graph Policies
```python
from smriti.graph import RelationGraphPolicy
from smriti.retrieval import HybridScoringConfig, retrieval_engine
from smriti.temporal import TemporalPolicy

cfg = HybridScoringConfig(
    lexical_weight=0.40,
    vector_weight=0.40,
    graph_weight=0.20,
    temporal_enabled=True,
    expired_validity_factor=0.70,
    graph_max_hops=2,
    temporal_policy=TemporalPolicy(),
)
hits = retrieval_engine.search(db=db, query="edge cache", workspace_id="ws-a", config=cfg)
```

---

## 6. Retrieval Evaluation Framework

A deterministic, standalone evaluation suite lives in `tests/evaluation/` and is completely isolated from application startup and production paths:

```bash
python -m tests.evaluation.runner --k 5
python -m tests.evaluation.runner --k 5 --json
```

Dataset (`tests/evaluation/dataset.py`): 10 deterministic cases across 7 categories (`lexical`, `vector`, `graph_multihop`, `temporal_freshness`, `contradiction`, `shared_auth`, `workspace_isolation`) using `MockEmbeddingProvider(dimension=64)`.

Metric definitions (`tests/evaluation/metrics.py`):
- **Recall@K:** `|top_K ∩ relevant| / |relevant|`
- **Precision@K:** `|top_K ∩ relevant| / min(K, len(top_K))`
- **MRR:** `1 / rank_of_first_relevant` (1-indexed; `0.0` if absent)
- **nDCG@K:** `DCG@K / IDCG@K` with `DCG@K = Σ (2^rel_i - 1) / log2(i + 1)`

Actual measured results (`K=5`, `mock-deterministic (dim=64)`):

| Mode | Recall@5 | Prec@5 | MRR | nDCG@5 | AvgMs | P95Ms | IsoViol | ShareLeak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lexical_only` | `0.9167` | `0.3875` | `1.0000` | `0.9190` | `4.840` | `8.044` | `0` | `0` |
| `vector_only` | `0.9583` | `0.4125` | `1.0000` | `0.9746` | `3.020` | `3.886` | `0` | `0` |
| `hybrid_default` | `0.9583` | `0.4125` | `1.0000` | `0.9866` | `6.736` | `9.689` | `0` | `0` |
| `hybrid_2hop` | `1.0000` | `0.4375` | `1.0000` | `1.0000` | `8.463` | `10.563` | `0` | `0` |

*Note: These results use an in-memory SQLite database, a small deterministic fixture, and mock 64-dim embeddings to verify ranking logic, signal integration, and zero leakage—they are not real-world semantic quality benchmarks.*
