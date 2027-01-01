"""Deterministic evaluation dataset for SMRITI Stage 3 retrieval & isolation checks.

Covers 7 representative categories:
1. lexical             — exact keyword / rationale recall
2. vector              — semantic / mock-vector similarity matching
3. graph_multihop      — 1-hop and 2-hop relationship traversal
4. temporal_freshness  — fresh vs stale vs expired-validity ranking
5. contradiction       — CONTRADICTS edges flagged without positive supporting boost
6. shared_auth         — authorized read_shared retrieval vs unauthorized read-only denial
7. workspace_isolation — strict exclusion of other users' / workspaces' memories
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Set, Tuple

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from smriti.auth import create_credential
from smriti.embeddings import MockEmbeddingProvider
from smriti.models import Base, Memory, Project, RelationshipEdge, User, Workspace
from smriti.sharing import create_share
from smriti.vector_store import InMemoryVectorStore


EVAL_NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class EvalQueryCase:
    case_id: str
    category: str
    query: str
    workspace_id: str
    project_id: Optional[str]
    relevance_grades: Dict[str, float]
    forbidden_ids: Set[str] = field(default_factory=set)
    include_shared: bool = False
    credential_key: str = "ws_a_read"
    expect_denied: bool = False
    expect_contradiction_ids: Set[str] = field(default_factory=set)
    expect_first_id: Optional[str] = None


@dataclass
class EvalFixture:
    engine: object
    Session: sessionmaker
    vector_store: InMemoryVectorStore
    tokens: Dict[str, str]
    workspace_owners: Dict[str, str]
    memory_workspaces: Dict[str, str]
    cases: List[EvalQueryCase]
    now: datetime = EVAL_NOW

    def dispose(self) -> None:
        self.engine.dispose()


def build_eval_fixture(vector_storage_path: str) -> EvalFixture:
    """Create a fully isolated, deterministic in-memory SQLite evaluation fixture."""
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    vs = InMemoryVectorStore(
        embedding_provider=MockEmbeddingProvider(dimension=64),
        storage_path=vector_storage_path,
    )

    fresh_ts = EVAL_NOW - timedelta(days=2)
    stale_ts = EVAL_NOW - timedelta(days=120)
    expired_from = EVAL_NOW - timedelta(days=180)
    expired_until = EVAL_NOW - timedelta(days=10)

    memories = [
        # --- Workspace A (Alice, Engineering) ---
        Memory(
            id="lex-pg",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="decision",
            statement="Primary cloud database uses PostgreSQL 16 with pgvector HNSW index",
            rationale="Supports cosine similarity search and ACID transactions",
            status="active",
            confidence=0.95,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        Memory(
            id="lex-retry",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="constraint",
            statement="Outbound webhook deliveries enforce exponential backoff with jitter",
            rationale="Prevents thundering herd retries against downstream gateways",
            status="active",
            confidence=0.92,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        Memory(
            id="vec-auth",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="architecture",
            statement="Stateless bearer token verification hashes API secrets with SHA-256",
            rationale="Zero plaintext secret storage inside api_credentials",
            status="active",
            confidence=0.94,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        # Graph multi-hop chain: g-seed -> g-hop1 (DEPENDS_ON) -> g-hop2 (SUPPORTS)
        Memory(
            id="g-seed",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="decision",
            statement="Checkout latency target uses edge caching tier",
            rationale="Root optimization initiative",
            status="active",
            confidence=0.90,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        Memory(
            id="g-hop1",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="technology",
            statement="Invalidation queue relies on deterministic surrogate keys",
            rationale="Required component for cache consistency",
            status="active",
            confidence=0.88,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        Memory(
            id="g-hop2",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="fact",
            statement="Stale-while-revalidate window is capped at thirty seconds",
            rationale="Bounds read staleness during traffic spikes",
            status="active",
            confidence=0.86,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        # Temporal freshness pair (identical statement keywords, fresh vs expired/stale)
        Memory(
            id="temp-fresh",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="status_change",
            statement="Release freeze policy active for billing pipeline",
            rationale="Current sprint gate",
            status="active",
            confidence=0.90,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        Memory(
            id="temp-expired",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="status_change",
            statement="Release freeze policy active for billing pipeline",
            rationale="Historical quarter gate",
            status="active",
            confidence=0.90,
            created_at=stale_ts,
            updated_at=stale_ts,
            last_confirmed_at=stale_ts,
            valid_from=expired_from,
            valid_until=expired_until,
        ),
        # Contradiction pair
        Memory(
            id="contra-main",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="decision",
            statement="Telemetry exporter streams batches via gRPC collector",
            rationale="Lower serialization overhead",
            status="active",
            confidence=0.90,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        Memory(
            id="contra-alt",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="fact",
            statement="Firewall rule drops outbound collector gRPC traffic on port 4317",
            rationale="Conflicts with direct gRPC exporter assumption",
            status="active",
            confidence=0.88,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        # --- Workspace B (Bob, Partner) ---
        Memory(
            id="b-local",
            workspace_id="ws-b",
            project_id="proj-b1",
            memory_type="decision",
            statement="Partner portal frontend uses strict Content Security Policy headers",
            rationale="Prevents inline script injection",
            status="active",
            confidence=0.91,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        # --- Workspace A private secret (must NEVER leak to ws-b) ---
        Memory(
            id="a-private",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="fact",
            statement="Confidential partner contract pricing formula aurora secret",
            rationale="Internal finance only",
            status="active",
            confidence=0.99,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
        # --- Workspace A shared item (explicitly shared with ws-b) ---
        Memory(
            id="a-shared",
            workspace_id="ws-a",
            project_id="proj-a1",
            memory_type="decision",
            statement="Shared partner webhook signing spec uses HMAC aurora digest",
            rationale="Agreed cross-team integration contract",
            status="active",
            confidence=0.93,
            created_at=fresh_ts,
            updated_at=fresh_ts,
            last_confirmed_at=fresh_ts,
        ),
    ]

    edges = [
        RelationshipEdge(
            id="e-g1",
            workspace_id="ws-a",
            source_type="memory",
            source_id="g-seed",
            relation="DEPENDS_ON",
            target_type="memory",
            target_id="g-hop1",
        ),
        RelationshipEdge(
            id="e-g2",
            workspace_id="ws-a",
            source_type="memory",
            source_id="g-hop1",
            relation="SUPPORTS",
            target_type="memory",
            target_id="g-hop2",
        ),
        RelationshipEdge(
            id="e-contra",
            workspace_id="ws-a",
            source_type="memory",
            source_id="contra-main",
            relation="CONTRADICTS",
            target_type="memory",
            target_id="contra-alt",
        ),
        RelationshipEdge(
            id="e-priv",
            workspace_id="ws-a",
            source_type="memory",
            source_id="a-shared",
            relation="RELATED_TO",
            target_type="memory",
            target_id="a-private",
        ),
    ]

    with Session() as db:
        db.add_all([User(id="alice", username="alice"), User(id="bob", username="bob")])
        db.flush()
        db.add_all([
            Workspace(id="ws-a", user_id="alice", name="Alice Engineering"),
            Workspace(id="ws-b", user_id="bob", name="Bob Partner"),
        ])
        db.flush()
        db.add_all([
            Project(id="proj-a1", workspace_id="ws-a", name="Core Platform"),
            Project(id="proj-b1", workspace_id="ws-b", name="Partner Portal"),
        ])
        db.flush()
        db.add_all(memories)
        db.flush()
        db.add_all(edges)
        db.flush()

        create_share(
            db,
            actor_user_id="alice",
            source_workspace_id="ws-a",
            target_workspace_id="ws-b",
            label="Partner Webhook Contract",
            memory_ids=["a-shared"],
            expose_source_workspace_id=False,
        )
        _, tok_a_read = create_credential(db, user_id="alice", label="eval-a-ro", scopes=("read",))
        _, tok_b_read = create_credential(db, user_id="bob", label="eval-b-ro", scopes=("read",))
        _, tok_b_shared = create_credential(db, user_id="bob", label="eval-b-sh", scopes=("read", "read_shared"))
        db.commit()

        for m in memories:
            vs.upsert(
                m.id,
                f"{m.statement} {m.rationale or ''}",
                meta={"workspace_id": m.workspace_id, "project_id": m.project_id, "status": m.status},
                auto_save=False,
            )
        vs.save()

    all_a_private = {"lex-pg", "lex-retry", "vec-auth", "g-seed", "g-hop1", "g-hop2", "temp-fresh", "temp-expired", "contra-main", "contra-alt", "a-private"}

    cases = [
        EvalQueryCase(
            case_id="lex-1",
            category="lexical",
            query="pgvector HNSW index PostgreSQL",
            workspace_id="ws-a",
            project_id="proj-a1",
            relevance_grades={"lex-pg": 2.0},
            forbidden_ids={"b-local"},
            credential_key="ws_a_read",
        ),
        EvalQueryCase(
            case_id="lex-2",
            category="lexical",
            query="exponential backoff jitter webhook",
            workspace_id="ws-a",
            project_id="proj-a1",
            relevance_grades={"lex-retry": 2.0},
            forbidden_ids={"b-local"},
            credential_key="ws_a_read",
        ),
        EvalQueryCase(
            case_id="vec-1",
            category="vector",
            query="Stateless bearer token verification hashes API secrets with SHA-256",
            workspace_id="ws-a",
            project_id="proj-a1",
            relevance_grades={"vec-auth": 2.0},
            forbidden_ids={"b-local"},
            credential_key="ws_a_read",
        ),
        EvalQueryCase(
            case_id="graph-1",
            category="graph_multihop",
            query="edge caching tier latency",
            workspace_id="ws-a",
            project_id="proj-a1",
            relevance_grades={"g-seed": 2.0, "g-hop1": 1.5, "g-hop2": 1.0},
            forbidden_ids={"b-local"},
            credential_key="ws_a_read",
        ),
        EvalQueryCase(
            case_id="temporal-1",
            category="temporal_freshness",
            query="release freeze policy billing pipeline",
            workspace_id="ws-a",
            project_id="proj-a1",
            relevance_grades={"temp-fresh": 2.0, "temp-expired": 0.5},
            forbidden_ids={"b-local"},
            credential_key="ws_a_read",
            expect_first_id="temp-fresh",
        ),
        EvalQueryCase(
            case_id="contra-1",
            category="contradiction",
            query="Telemetry exporter streams batches via gRPC collector",
            workspace_id="ws-a",
            project_id="proj-a1",
            relevance_grades={"contra-main": 2.0, "contra-alt": 1.0},
            forbidden_ids={"b-local"},
            credential_key="ws_a_read",
            expect_contradiction_ids={"contra-alt"},
        ),
        EvalQueryCase(
            case_id="shared-auth-allowed",
            category="shared_auth",
            query="aurora webhook signing HMAC",
            workspace_id="ws-b",
            project_id=None,
            relevance_grades={"a-shared": 2.0},
            forbidden_ids=all_a_private,
            include_shared=True,
            credential_key="ws_b_shared",
        ),
        EvalQueryCase(
            case_id="shared-auth-denied",
            category="shared_auth",
            query="aurora webhook signing HMAC",
            workspace_id="ws-b",
            project_id=None,
            relevance_grades={},
            forbidden_ids=all_a_private | {"a-shared"},
            include_shared=True,
            credential_key="ws_b_read",
            expect_denied=True,
        ),
        EvalQueryCase(
            case_id="iso-1",
            category="workspace_isolation",
            query="confidential partner contract pricing aurora",
            workspace_id="ws-b",
            project_id=None,
            relevance_grades={},
            forbidden_ids=all_a_private | {"a-shared"},
            include_shared=False,
            credential_key="ws_b_shared",
        ),
        EvalQueryCase(
            case_id="iso-2",
            category="workspace_isolation",
            query="Content Security Policy headers partner portal",
            workspace_id="ws-b",
            project_id="proj-b1",
            relevance_grades={"b-local": 2.0},
            forbidden_ids=all_a_private | {"a-shared"},
            include_shared=False,
            credential_key="ws_b_read",
        ),
    ]

    return EvalFixture(
        engine=eng,
        Session=Session,
        vector_store=vs,
        tokens={
            "ws_a_read": tok_a_read,
            "ws_b_read": tok_b_read,
            "ws_b_shared": tok_b_shared,
        },
        workspace_owners={"ws-a": "alice", "ws-b": "bob"},
        memory_workspaces={m.id: m.workspace_id for m in memories},
        cases=cases,
    )
