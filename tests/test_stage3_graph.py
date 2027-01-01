"""Focused tests for SMRITI Stage 3, Task 3.3:
Relation-Aware Multi-Hop Graph Intelligence.
"""

import os
import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

from smriti.embeddings import MockEmbeddingProvider
from smriti.graph import (
    KnowledgeGraphService,
    MAX_GRAPH_HOPS,
    RelationGraphPolicy,
)
from smriti.models import Base, Memory, Project, RelationshipEdge, Task, User, Workspace
from smriti.retrieval import HybridRetrievalEngine
import smriti.vector_store as vs_module
from smriti.vector_store import InMemoryVectorStore


@pytest.fixture
def graph_s3_db(tmp_path):
    db_file = tmp_path / "graph_s3.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        db.add_all([User(id="u1", username="alice"), User(id="u2", username="bob")])
        db.flush()
        db.add_all([
            Workspace(id="ws-a", user_id="u1", name="WS A", is_default=True),
            Workspace(id="ws-b", user_id="u2", name="WS B", is_default=True),
        ])
        db.flush()
        db.add_all([
            Project(id="p-a1", workspace_id="ws-a", name="Proj A1"),
            Project(id="p-a2", workspace_id="ws-a", name="Proj A2"),
            Project(id="p-b1", workspace_id="ws-b", name="Proj B1"),
        ])
        db.flush()
        db.add_all([
            Memory(id="m0", workspace_id="ws-a", project_id="p-a1", memory_type="decision", statement="Seed architecture decision", status="active"),
            Memory(id="m1", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Hop 1 supporting fact", status="active"),
            Memory(id="m2", workspace_id="ws-a", project_id="p-a1", memory_type="solution", statement="Hop 2 linked solution", status="active"),
            Memory(id="m3", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Hop 3 deep fact", status="active"),
            Memory(id="m4", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Hop 4 beyond default 3", status="active"),
            Memory(id="m-contra", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Contradictory claim", status="active"),
            Memory(id="m-sup", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Superseded legacy claim", status="superseded"),
            Memory(id="m-forg", workspace_id="ws-a", project_id="p-a1", memory_type="fact", statement="Forgotten memory", status="forgotten"),
            Memory(id="m-p2", workspace_id="ws-a", project_id="p-a2", memory_type="fact", statement="Other project memory", status="active"),
            Memory(id="m-coex-ok", workspace_id="ws-a", project_id=None, memory_type="fact", statement="Coexists same ws", status="active"),
            Memory(id="m-coex-null", workspace_id="ws-a", project_id=None, memory_type="fact", statement="Coexists null edge", status="active"),
            Memory(id="m-b1", workspace_id="ws-b", project_id="p-b1", memory_type="fact", statement="Cross-ws secret B1", status="active"),
            Memory(id="m-b2", workspace_id="ws-b", project_id="p-b1", memory_type="fact", statement="Cross-ws secret B2", status="active"),
            Memory(id="m-bridge-after-b", workspace_id="ws-a", project_id=None, memory_type="fact", statement="Reachable only via m-b1", status="active"),
        ])
        db.add_all([
            # Explicit chain: m0 -> m1 -> m2 -> m3 -> m4
            RelationshipEdge(id="e01", workspace_id="ws-a", source_type="memory", source_id="m0", relation="SUPPORTS", target_type="memory", target_id="m1"),
            RelationshipEdge(id="e12", workspace_id="ws-a", source_type="memory", source_id="m1", relation="DEPENDS_ON", target_type="memory", target_id="m2"),
            RelationshipEdge(id="e23", workspace_id="ws-a", source_type="memory", source_id="m2", relation="RELATED_TO", target_type="memory", target_id="m3"),
            RelationshipEdge(id="e34", workspace_id="ws-a", source_type="memory", source_id="m3", relation="RELATED_TO", target_type="memory", target_id="m4"),
            # Cycle back to m0
            RelationshipEdge(id="e20-cycle", workspace_id="ws-a", source_type="memory", source_id="m2", relation="MENTIONS", target_type="memory", target_id="m0"),
            # Alternate higher-weight direct path m0 --HAS_SOLUTION--> m2 (duplicate-path deduplication)
            RelationshipEdge(id="e02-alt", workspace_id="ws-a", source_type="memory", source_id="m0", relation="HAS_SOLUTION", target_type="memory", target_id="m2"),
            # Contradictory edge
            RelationshipEdge(id="e0c", workspace_id="ws-a", source_type="memory", source_id="m0", relation="CONTRADICTS", target_type="memory", target_id="m-contra"),
            # Supersession edge
            RelationshipEdge(id="e0s", workspace_id="ws-a", source_type="memory", source_id="m0", relation="SUPERSEDES", target_type="memory", target_id="m-sup"),
            # Forgotten and dangling endpoints
            RelationshipEdge(id="e0f", workspace_id="ws-a", source_type="memory", source_id="m0", relation="RELATED_TO", target_type="memory", target_id="m-forg"),
            RelationshipEdge(id="e0d", workspace_id="ws-a", source_type="memory", source_id="m0", relation="RELATED_TO", target_type="memory", target_id="missing-id"),
            # Cross-project edge within ws-a
            RelationshipEdge(id="e0p2", workspace_id="ws-a", source_type="memory", source_id="m0", relation="RELATED_TO", target_type="memory", target_id="m-p2"),
            # COEXISTS_WITH isolation (valid ws-a vs NULL workspace_id)
            RelationshipEdge(id="eco-ok", workspace_id="ws-a", source_type="memory", source_id="m0", relation="COEXISTS_WITH", target_type="memory", target_id="m-coex-ok"),
            RelationshipEdge(id="eco-null", workspace_id=None, source_type="memory", source_id="m0", relation="COEXISTS_WITH", target_type="memory", target_id="m-coex-null"),
            # Forged cross-workspace bridge: m0 -> m-b1 -> m-bridge-after-b
            RelationshipEdge(id="e0b1", workspace_id="ws-a", source_type="memory", source_id="m0", relation="RELATED_TO", target_type="memory", target_id="m-b1"),
            RelationshipEdge(id="eb1a", workspace_id="ws-a", source_type="memory", source_id="m-b1", relation="RELATED_TO", target_type="memory", target_id="m-bridge-after-b"),
            # Legit ws-b edge
            RelationshipEdge(id="eb12", workspace_id="ws-b", source_type="memory", source_id="m-b1", relation="SUPPORTS", target_type="memory", target_id="m-b2"),
        ])
        db.commit()
        yield db, Session, engine
    finally:
        db.close()
        engine.dispose()


def test_one_two_three_hop_and_max_depth_enforcement(graph_s3_db):
    db, _, _ = graph_s3_db
    svc = KnowledgeGraphService()
    explicit_rels = {"SUPPORTS", "DEPENDS_ON", "RELATED_TO", "HAS_SOLUTION", "MENTIONS"}

    h1 = svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=1, workspace_id="ws-a", allowed_relations=explicit_rels)
    h1_ids = {h.memory_id for h in h1}
    assert {"m1", "m2", "m-p2"}.issubset(h1_ids)
    assert "m3" not in h1_ids and "m4" not in h1_ids

    h2 = svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=2, workspace_id="ws-a", allowed_relations=explicit_rels)
    h2_ids = {h.memory_id for h in h2}
    assert "m3" in h2_ids and "m4" not in h2_ids

    h3 = svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=3, workspace_id="ws-a", allowed_relations=explicit_rels)
    h3_ids = {h.memory_id for h in h3}
    assert "m3" in h3_ids and "m4" in h3_ids

    # max_hops <= 0 returns empty; unreasonable depth safely clamped
    assert svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=0, workspace_id="ws-a") == []
    h_clamped = svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=MAX_GRAPH_HOPS + 50, workspace_id="ws-a", allowed_relations=explicit_rels)
    assert "m-b1" not in {h.memory_id for h in h_clamped}


def test_fanout_limit_cycle_prevention_and_deduplication(graph_s3_db):
    db, _, _ = graph_s3_db
    svc = KnowledgeGraphService()

    # Add 15 extra sibling edges off m0 to test max_fanout enforcement
    for i in range(15):
        mid = f"m-fan-{i:02d}"
        db.add(Memory(id=mid, workspace_id="ws-a", project_id=None, memory_type="fact", statement=f"Fanout {i}", status="active"))
        db.add(RelationshipEdge(id=f"e-fan-{i:02d}", workspace_id="ws-a", source_type="memory", source_id="m0", relation="RELATED_TO", target_type="memory", target_id=mid))
    db.commit()

    hits_capped = svc.find_connected_memories_weighted_db(
        db, ["memory:m0"], max_hops=1, workspace_id="ws-a", allowed_relations={"RELATED_TO"}, max_fanout=3
    )
    assert len(hits_capped) <= 3

    # Cycle prevention: seed m0 never appears in its own output, no duplicate memory IDs
    hits_all = svc.find_connected_memories_weighted_db(
        db, ["memory:m0"], max_hops=3, workspace_id="ws-a", allowed_relations={"SUPPORTS", "DEPENDS_ON", "HAS_SOLUTION", "MENTIONS"}
    )
    ids = [h.memory_id for h in hits_all]
    assert "m0" not in ids
    assert len(ids) == len(set(ids))

    # Deduplication picks highest-scoring direct HAS_SOLUTION path over 2-hop SUPPORTS->DEPENDS_ON
    m2_hit = [h for h in hits_all if h.memory_id == "m2"][0]
    assert m2_hit.min_hop == 1
    assert m2_hit.best_relation == "HAS_SOLUTION"
    assert m2_hit.path == ("memory:m0", "memory:m2")
    assert m2_hit.score == pytest.approx(1.0)


def test_relationship_weights_contradictions_and_supersession(graph_s3_db):
    db, _, _ = graph_s3_db
    svc = KnowledgeGraphService()

    hits = svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=1, workspace_id="ws-a")
    by_id = {h.memory_id: h for h in hits}

    # HAS_SOLUTION (1.0) > SUPPORTS (0.9) > RELATED_TO (0.7) > COEXISTS_WITH (0.6)
    assert by_id["m2"].score > by_id["m1"].score > by_id["m-p2"].score > by_id["m-coex-ok"].score

    # CONTRADICTS is flagged and has score 0.0 (never treated as supporting boost)
    assert by_id["m-contra"].is_contradictory is True
    assert by_id["m-contra"].score == 0.0

    # SUPERSEDES excluded when include_superseded=False, surfaced with flag when True
    assert "m-sup" not in by_id
    hits_sup = svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=1, workspace_id="ws-a", include_superseded=True)
    by_id_sup = {h.memory_id: h for h in hits_sup}
    assert "m-sup" in by_id_sup
    assert by_id_sup["m-sup"].is_supersession is True
    assert by_id_sup["m-sup"].score == 0.0

    # Custom policy weight override works deterministically
    custom_policy = RelationGraphPolicy(relation_weights={"SUPPORTS": 1.0, "HAS_SOLUTION": 0.2})
    custom_hits = {h.memory_id: h for h in svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=1, workspace_id="ws-a", policy=custom_policy)}
    assert custom_hits["m1"].score > custom_hits["m2"].score


def test_isolation_coexists_dangling_deleted_and_determinism(graph_s3_db):
    db, _, _ = graph_s3_db
    svc = KnowledgeGraphService()

    hits_a = svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=3, workspace_id="ws-a")
    ids_a = {h.memory_id for h in hits_a}

    assert "m-coex-ok" in ids_a
    assert "m-coex-null" not in ids_a          # NULL COEXISTS_WITH blocked
    assert "m-b1" not in ids_a                 # Cross-workspace forged edge blocked
    assert "m-b2" not in ids_a
    assert "m-bridge-after-b" not in ids_a     # Indirect bridge through ws-b blocked!
    assert "m-forg" not in ids_a               # Forgotten excluded
    assert "missing-id" not in ids_a           # Dangling ignored

    # Project-scoped authorization excludes m-p2 and unprojected m-coex-ok
    hits_p1 = svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=2, workspace_id="ws-a", project_id="p-a1")
    ids_p1 = {h.memory_id for h in hits_p1}
    assert "m-p2" not in ids_p1
    assert "m-coex-ok" not in ids_p1
    assert "m1" in ids_p1 and "m2" in ids_p1

    # Deterministic repeated calls return identical order and paths
    hits_a_repeat = svc.find_connected_memories_weighted_db(db, ["memory:m0"], max_hops=3, workspace_id="ws-a")
    assert [(h.memory_id, h.path, h.score) for h in hits_a] == [(h.memory_id, h.path, h.score) for h in hits_a_repeat]


def test_retrieval_integrates_path_metadata_and_contradiction_flag(graph_s3_db, tmp_path, monkeypatch):
    db, _, _ = graph_s3_db
    empty_vs = InMemoryVectorStore(MockEmbeddingProvider(dimension=64), storage_path=str(tmp_path / "vec.json"))
    monkeypatch.setattr(vs_module, "_vector_store_instance", empty_vs)
    monkeypatch.setattr(vs_module, "vector_store", empty_vs)
    monkeypatch.setattr("smriti.retrieval.vector_store", empty_vs)

    results = HybridRetrievalEngine().search(db=db, query="Seed architecture", workspace_id="ws-a", project_id="p-a1", limit=10)
    by_id = {r.id: r for r in results}

    assert "m2" in by_id
    assert by_id["m2"].metadata["graph_path"]["relation"] == "HAS_SOLUTION"
    assert by_id["m2"].metadata["graph_path"]["hops"] == 1
    assert by_id["m2"].metadata["graph_path"]["path"] == ["memory:m0", "memory:m2"]

    assert "m-contra" in by_id
    assert by_id["m-contra"].metadata["has_contradiction"] is True
    assert by_id["m-contra"].score == 0.0
    assert by_id["m-contra"].score < by_id["m2"].score


def test_postgres_recursive_cte_traversal():
    if not os.environ.get("SMRITI_PG_TESTS"):
        pytest.skip("Requires PostgreSQL (SMRITI_PG_TESTS=1)")

    pg_url = os.environ["SMRITI_DATABASE_URL"]
    engine = create_engine(pg_url, pool_pre_ping=True)
    Session = sessionmaker(bind=engine)
    sql_seen = []

    def _capture(conn, cursor, statement, parameters, context, executemany):
        sql_seen.append(statement)

    with Session() as db:
        db.execute(text("TRUNCATE TABLE relationship_edges, embedding_metadata, memories, projects, workspaces, users CASCADE"))
        db.add_all([User(id="pu1", username="pa"), User(id="pu2", username="pb")])
        db.flush()
        db.add_all([Workspace(id="pws-a", user_id="pu1", name="PA"), Workspace(id="pws-b", user_id="pu2", name="PB")])
        db.flush()
        db.add_all([
            Memory(id="pm0", workspace_id="pws-a", memory_type="decision", statement="PG seed", status="active"),
            Memory(id="pm1", workspace_id="pws-a", memory_type="fact", statement="PG hop1", status="active"),
            Memory(id="pm2", workspace_id="pws-a", memory_type="fact", statement="PG hop2", status="active"),
            Memory(id="pm3", workspace_id="pws-a", memory_type="fact", statement="PG hop2 via shortcut", status="active"),
            Memory(id="pm4", workspace_id="pws-a", memory_type="fact", statement="PG hop3 via shortcut", status="active"),
            Memory(id="pm-c", workspace_id="pws-a", memory_type="fact", statement="PG contra", status="active"),
            Memory(id="pm-b", workspace_id="pws-b", memory_type="fact", statement="PG cross-ws", status="active"),
            Memory(id="pm-bridge", workspace_id="pws-a", memory_type="fact", statement="PG bridge target", status="active"),
        ])
        db.add_all([
            RelationshipEdge(id="pe01", workspace_id="pws-a", source_type="memory", source_id="pm0", relation="SUPPORTS", target_type="memory", target_id="pm1"),
            RelationshipEdge(id="pe12", workspace_id="pws-a", source_type="memory", source_id="pm1", relation="DEPENDS_ON", target_type="memory", target_id="pm2"),
            RelationshipEdge(id="pe23", workspace_id="pws-a", source_type="memory", source_id="pm2", relation="RELATED_TO", target_type="memory", target_id="pm3"),
            RelationshipEdge(id="pe34", workspace_id="pws-a", source_type="memory", source_id="pm3", relation="RELATED_TO", target_type="memory", target_id="pm4"),
            RelationshipEdge(id="pe0c", workspace_id="pws-a", source_type="memory", source_id="pm0", relation="CONTRADICTS", target_type="memory", target_id="pm-c"),
            RelationshipEdge(id="pe-cyc", workspace_id="pws-a", source_type="memory", source_id="pm2", relation="MENTIONS", target_type="memory", target_id="pm0"),
            RelationshipEdge(id="pe-xws", workspace_id="pws-a", source_type="memory", source_id="pm0", relation="RELATED_TO", target_type="memory", target_id="pm-b"),
            RelationshipEdge(id="pe-brg", workspace_id="pws-a", source_type="memory", source_id="pm-b", relation="RELATED_TO", target_type="memory", target_id="pm-bridge"),
        ])
        db.commit()

        event.listen(engine, "before_cursor_execute", _capture)
        try:
            hits = KnowledgeGraphService().find_connected_memories_weighted_db(
                db, ["memory:pm0"], max_hops=3, workspace_id="pws-a",
                allowed_relations={"SUPPORTS", "DEPENDS_ON", "RELATED_TO", "CONTRADICTS", "MENTIONS"},
            )
        finally:
            event.remove(engine, "before_cursor_execute", _capture)

        assert any("WITH RECURSIVE" in s.upper() for s in sql_seen), "Expected PostgreSQL WITH RECURSIVE CTE"
        by_id = {h.memory_id: h for h in hits}
        assert {"pm1", "pm2", "pm3", "pm4", "pm-c"}.issubset(by_id.keys())
        assert "pm0" not in by_id
        assert "pm-b" not in by_id
        assert "pm-bridge" not in by_id
        assert by_id["pm-c"].is_contradictory is True and by_id["pm-c"].score == 0.0
        # pm0 --SUPPORTS--> pm1 (1 hop, weight 0.90)
        assert by_id["pm1"].min_hop == 1
        # pm2 reached via 1-hop undirected MENTIONS (0.45) AND 2-hop SUPPORTS->DEPENDS_ON (0.90*0.6 = 0.54); best path wins!
        assert by_id["pm2"].min_hop == 2 and by_id["pm2"].best_relation == "DEPENDS_ON"
        # pm3 reached in 2 hops via pm0 -> pm2 -> pm3; pm4 reached in 3 hops via pm0 -> pm2 -> pm3 -> pm4
        assert by_id["pm3"].min_hop == 2
        assert by_id["pm4"].min_hop == 3
    engine.dispose()
