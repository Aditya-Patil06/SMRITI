from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Dict, Any, List, Mapping, Optional
from sqlalchemy.orm import Session
from sqlalchemy import or_
from smriti.models import Memory
from smriti.schemas import FreshnessMetadata, SearchResultItem
from smriti.temporal import TemporalPolicy, assess_freshness, ensure_utc, temporal_decay_factor
from smriti.vector_store import DEFAULT_CONFIDENCE, vector_store, VectorFilter
from smriti.graph import MAX_CONFIGURABLE_HOPS, graph_service


def _default_status_factors() -> Dict[str, float]:
    return {
        "active": 1.00,
        "conflicting": 0.90,
        "review_required": 0.85,
        "source_unavailable": 0.85,
        "deprecated": 0.55,
        "superseded": 0.50,
    }


@dataclass(frozen=True)
class HybridScoringConfig:
    """Configurable weights and policies for calibrated hybrid retrieval.

    Default weights are intentionally conservative: direct lexical + vector matches
    (0.40 + 0.40 = 0.80) cannot be overwhelmed by a graph-only neighbor (0.20).
    """

    lexical_weight: float = 0.40
    vector_weight: float = 0.40
    graph_weight: float = 0.20
    temporal_enabled: bool = True
    expired_validity_factor: float = 0.70
    status_factors: Mapping[str, float] = field(default_factory=_default_status_factors)
    graph_max_hops: int = 1
    graph_max_fanout: Optional[int] = None
    temporal_policy: Optional[TemporalPolicy] = None

    def __post_init__(self) -> None:
        for name, val in (
            ("lexical_weight", self.lexical_weight),
            ("vector_weight", self.vector_weight),
            ("graph_weight", self.graph_weight),
        ):
            if val < 0:
                raise ValueError(f"{name} must be >= 0.")
        if not (0.0 < self.expired_validity_factor <= 1.0):
            raise ValueError("expired_validity_factor must be in (0.0, 1.0].")


DEFAULT_HYBRID_CONFIG = HybridScoringConfig()


def _safe_confidence(value: Optional[float]) -> float:
    """Return float confidence, falling back to DEFAULT_CONFIDENCE (1.0) when NULL."""
    return float(value) if value is not None else DEFAULT_CONFIDENCE


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def _freshness_for(memory: Memory, now_utc: datetime, policy: Optional[TemporalPolicy]) -> FreshnessMetadata:
    return FreshnessMetadata(**assess_freshness(memory, now=now_utc, policy=policy).to_metadata_dict())


def _extract_query_tokens(query_clean: str) -> List[str]:
    """Extract unique lowercase query tokens (falling back to short tokens if needed)."""
    raw = re.findall(r"\w+", query_clean.lower())
    long_tokens = [t for t in raw if len(t) > 2]
    chosen = long_tokens if long_tokens else raw
    seen = set()
    ordered: List[str] = []
    for tok in chosen:
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered


def _compute_lexical_score(memory: Memory, tokens: List[str]) -> float:
    """Compute normalized lexical token-coverage score in [0.0, 1.0]."""
    if not tokens:
        return 0.0
    stmt_lower = (memory.statement or "").lower()
    rat_lower = (memory.rationale or "").lower()
    type_lower = (memory.memory_type or "").lower()

    stmt_hits = sum(1 for t in tokens if t in stmt_lower)
    rat_hits = sum(1 for t in tokens if t in rat_lower)
    type_hit = 1.0 if any(t in type_lower for t in tokens) else 0.0

    total = float(len(tokens))
    raw_cov = min(1.0, 0.70 * (stmt_hits / total) + 0.20 * (rat_hits / total) + 0.10 * type_hit)
    if raw_cov <= 0.0:
        return 0.0
    conf = _clamp01(_safe_confidence(memory.confidence))
    return _clamp01(raw_cov * (0.80 + 0.20 * conf))


class HybridRetrievalEngine:
    """Combines normalized lexical, vector, relation-aware graph, and temporal signals."""

    def search(
        self,
        db: Session,
        query: str,
        project_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        limit: int = 15,
        include_superseded: bool = False,
        now: Optional[datetime] = None,
        config: Optional[HybridScoringConfig] = None,
        max_hops: Optional[int] = None,
        max_fanout: Optional[int] = None,
        temporal_enabled: Optional[bool] = None,
        shared_index: Optional[Any] = None,
    ) -> List[SearchResultItem]:
        query_clean = query.strip()
        if not query_clean or limit <= 0:
            return []

        cfg = config or DEFAULT_HYBRID_CONFIG
        use_temporal = cfg.temporal_enabled if temporal_enabled is None else bool(temporal_enabled)
        effective_hops = cfg.graph_max_hops if max_hops is None else max(0, min(int(max_hops), MAX_CONFIGURABLE_HOPS))
        effective_fanout = cfg.graph_max_fanout if max_fanout is None else max_fanout
        now_utc = ensure_utc(now) or datetime.now(timezone.utc)
        tokens = _extract_query_tokens(query_clean)

        # Accumulate per-memory normalized signals and hydrated ORM object
        memories_by_id: Dict[str, Memory] = {}
        signals: Dict[str, Dict[str, Any]] = {}

        def _entry(mid: str) -> Dict[str, Any]:
            return signals.setdefault(
                mid,
                {
                    "lexical": 0.0,
                    "vector": 0.0,
                    "graph": 0.0,
                    "graph_path": None,
                    "has_contradiction": False,
                },
            )

        # 1. Lexical / Keyword Search in Database
        shared_mem_ids = list(shared_index.memory_ids) if (shared_index is not None and shared_index.memory_ids) else []
        mem_q = db.query(Memory)
        if not include_superseded:
            mem_q = mem_q.filter(Memory.status.notin_(["superseded", "forgotten"]))
        else:
            mem_q = mem_q.filter(Memory.status != "forgotten")

        if workspace_id:
            if project_id:
                owned_cond = (Memory.workspace_id == workspace_id) & (Memory.project_id == project_id)
            else:
                owned_cond = (Memory.workspace_id == workspace_id)
            if shared_mem_ids:
                mem_q = mem_q.filter(or_(owned_cond, Memory.id.in_(shared_mem_ids)))
            else:
                mem_q = mem_q.filter(owned_cond)
        elif project_id:
            mem_q = mem_q.filter(Memory.project_id == project_id)

        if tokens:
            filters = [
                or_(
                    Memory.statement.ilike(f"%{t}%"),
                    Memory.rationale.ilike(f"%{t}%"),
                    Memory.memory_type.ilike(f"%{t}%"),
                )
                for t in tokens
            ]
            lexical_mems = mem_q.filter(or_(*filters)).limit(limit * 2).all()
            for m in lexical_mems:
                memories_by_id[m.id] = m
                _entry(m.id)["lexical"] = _compute_lexical_score(m, tokens)

        # 2. Vector Semantic Search (reuses caller-owned DB session when supported)
        vec_hits = list(vector_store.search(
            query=query_clean,
            top_k=limit * 2,
            filters=VectorFilter(
                workspace_id=workspace_id,
                project_id=project_id,
                include_superseded=include_superseded,
            ),
            session=db,
        ))
        if shared_mem_ids:
            shared_vec_hits = vector_store.search(
                query=query_clean,
                top_k=limit * 2,
                filters=VectorFilter(
                    allowed_doc_ids=shared_mem_ids,
                    include_superseded=include_superseded,
                ),
                session=db,
            )
            vec_hits.extend(shared_vec_hits)

        shared_mem_set = set(shared_mem_ids)
        missing_vec_ids = [doc_id for doc_id, _, _ in vec_hits if doc_id not in memories_by_id]
        if missing_vec_ids:
            v_q = db.query(Memory).filter(Memory.id.in_(missing_vec_ids))
            if workspace_id:
                owned_cond = (Memory.workspace_id == workspace_id) & (Memory.project_id == project_id) if project_id else (Memory.workspace_id == workspace_id)
                if shared_mem_set:
                    v_q = v_q.filter(or_(owned_cond, Memory.id.in_(list(shared_mem_set))))
                else:
                    v_q = v_q.filter(owned_cond)
            elif project_id:
                v_q = v_q.filter(Memory.project_id == project_id)
            for mem in v_q.all():
                if mem.status != "forgotten" and (include_superseded or mem.status != "superseded"):
                    memories_by_id[mem.id] = mem

        for doc_id, sim_score, _meta in vec_hits:
            if doc_id not in memories_by_id:
                continue
            vec_norm = _clamp01(float(sim_score))
            entry = _entry(doc_id)
            if vec_norm > entry["vector"]:
                entry["vector"] = vec_norm

        # 3. Relation-Aware Multi-Seed Graph Expansion (batched single traversal)
        if signals and effective_hops > 0:
            # Seed owned-workspace graph expansion strictly from owned workspace memories
            owned_signals = {
                mid: s for mid, s in signals.items()
                if mid in memories_by_id and (not workspace_id or memories_by_id[mid].workspace_id == workspace_id)
            }
            if owned_signals:
                prelim_scores = {
                    mid: cfg.lexical_weight * s["lexical"] + cfg.vector_weight * s["vector"]
                    for mid, s in owned_signals.items()
                }
                top_seed_ids = [
                    f"memory:{mid}"
                    for mid in sorted(prelim_scores.keys(), key=lambda m_id: (-prelim_scores[m_id], m_id))[:3]
                ]
                graph_hits = graph_service.find_connected_memories_weighted_db(
                    db=db,
                    seed_node_ids=top_seed_ids,
                    max_hops=effective_hops,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    include_superseded=include_superseded,
                    max_fanout=effective_fanout,
                )

                missing_graph_ids = [gh.memory_id for gh in graph_hits if gh.memory_id not in memories_by_id]
                if missing_graph_ids:
                    g_q = db.query(Memory).filter(Memory.id.in_(missing_graph_ids))
                    if workspace_id is not None:
                        g_q = g_q.filter(Memory.workspace_id == workspace_id)
                    if project_id is not None:
                        g_q = g_q.filter(Memory.project_id == project_id)
                    for conn_mem in g_q.all():
                        if conn_mem.status != "forgotten" and (include_superseded or conn_mem.status != "superseded"):
                            memories_by_id[conn_mem.id] = conn_mem

                for gh in graph_hits:
                    if gh.memory_id not in memories_by_id:
                        continue
                    entry = _entry(gh.memory_id)
                    entry["graph_path"] = gh.to_metadata_dict()
                    if gh.is_contradictory:
                        entry["has_contradiction"] = True
                        # Contradictory paths never receive a positive supporting boost.
                        entry["graph"] = 0.0
                    else:
                        entry["graph"] = max(entry["graph"], _clamp01(float(gh.score)))

                # Flag direct CONTRADICTS edges between two already-seeded owned candidates
                # (seed-to-seed edges are excluded from multi-hop traversal results).
                owned_cand_ids = [
                    mid for mid in signals.keys()
                    if mid in memories_by_id and (not workspace_id or memories_by_id[mid].workspace_id == workspace_id)
                ]
                if len(owned_cand_ids) >= 2 and workspace_id is not None:
                    from smriti.graph import CONTRADICTORY_RELATIONS, _normalize_relation
                    from smriti.models import RelationshipEdge
                    direct_edges = (
                        db.query(RelationshipEdge)
                        .filter(
                            RelationshipEdge.workspace_id == workspace_id,
                            RelationshipEdge.source_type == "memory",
                            RelationshipEdge.target_type == "memory",
                            RelationshipEdge.source_id.in_(owned_cand_ids),
                            RelationshipEdge.target_id.in_(owned_cand_ids),
                        )
                        .all()
                    )
                    for de in direct_edges:
                        rel_norm = _normalize_relation(de.relation)
                        if rel_norm in CONTRADICTORY_RELATIONS:
                            for end_a, end_b in ((de.source_id, de.target_id), (de.target_id, de.source_id)):
                                ent = _entry(end_b)
                                ent["has_contradiction"] = True
                                ent["graph"] = 0.0
                                if ent["graph_path"] is None:
                                    ent["graph_path"] = {
                                        "source_node_id": f"memory:{end_a}",
                                        "hops": 1,
                                        "relation": rel_norm,
                                        "path": [f"memory:{end_a}", f"memory:{end_b}"],
                                        "relations": [rel_norm],
                                        "graph_score": 0.0,
                                        "is_contradictory": True,
                                        "is_supersession": False,
                                    }

            # Explicit allowlisted shared edges ONLY (never traverse unshared source nodes or edges)
            if shared_index is not None and shared_index.allowed_edges:
                from smriti.graph import CONTRADICTORY_RELATIONS, DEFAULT_RELATION_GRAPH_POLICY, SUPERSESSION_RELATIONS, _normalize_relation
                allowed_mem_set = shared_index.memory_ids
                seed_shared_ids = {mid for mid in signals.keys() if mid in allowed_mem_set}
                if seed_shared_ids:
                    missing_sh_ids: List[str] = []
                    for edge, _sh in shared_index.allowed_edges:
                        if edge.source_id in seed_shared_ids and edge.target_id in allowed_mem_set and edge.target_id not in memories_by_id:
                            missing_sh_ids.append(edge.target_id)
                        elif edge.target_id in seed_shared_ids and edge.source_id in allowed_mem_set and edge.source_id not in memories_by_id:
                            missing_sh_ids.append(edge.source_id)
                    if missing_sh_ids:
                        for sm in db.query(Memory).filter(Memory.id.in_(set(missing_sh_ids))).all():
                            if sm.status != "forgotten" and (include_superseded or sm.status != "superseded"):
                                memories_by_id[sm.id] = sm
                    for edge, sh in shared_index.allowed_edges:
                        rel_norm = _normalize_relation(edge.relation)
                        if rel_norm in SUPERSESSION_RELATIONS and not include_superseded:
                            continue
                        pair = None
                        if edge.source_id in seed_shared_ids and edge.target_id in memories_by_id and edge.target_id in allowed_mem_set:
                            pair = (edge.source_id, edge.target_id)
                        elif edge.target_id in seed_shared_ids and edge.source_id in memories_by_id and edge.source_id in allowed_mem_set:
                            pair = (edge.target_id, edge.source_id)
                        if pair is None:
                            continue
                        src_id, dst_id = pair
                        entry = _entry(dst_id)
                        is_contra = rel_norm in CONTRADICTORY_RELATIONS
                        w = 0.0 if is_contra else DEFAULT_RELATION_GRAPH_POLICY.weight_for(rel_norm)
                        entry["graph_path"] = {
                            "source_node_id": f"memory:{src_id}",
                            "hops": 1,
                            "relation": rel_norm,
                            "path": [f"memory:{src_id}", f"memory:{dst_id}"],
                            "relations": [rel_norm],
                            "graph_score": round(w, 6),
                            "is_contradictory": is_contra,
                            "is_supersession": rel_norm in SUPERSESSION_RELATIONS,
                            "share_id": sh.id,
                        }
                        if is_contra:
                            entry["has_contradiction"] = True
                        else:
                            entry["graph"] = max(entry["graph"], _clamp01(w))

        # 4. Calibrated Score Fusion (normalized signals + temporal decay + status factor)
        results: List[SearchResultItem] = []
        for mid, entry in signals.items():
            mem = memories_by_id.get(mid)
            if mem is None:
                continue

            lex_norm = entry["lexical"]
            vec_norm = entry["vector"]
            graph_norm = entry["graph"]

            base_score = (
                cfg.lexical_weight * lex_norm
                + cfg.vector_weight * vec_norm
                + cfg.graph_weight * graph_norm
            )

            freshness = assess_freshness(mem, now=now_utc, policy=cfg.temporal_policy)
            if use_temporal:
                temporal_mult = temporal_decay_factor(mem, now=now_utc, policy=cfg.temporal_policy)
                if freshness.state == "expired_validity":
                    temporal_mult *= cfg.expired_validity_factor
            else:
                temporal_mult = 1.0

            status_key = (mem.status or "").strip().lower()
            status_mult = float(cfg.status_factors.get(status_key, 1.0))

            final_score = round(base_score * temporal_mult * status_mult, 6)

            shared_prov = shared_index.provenance_for(mem.id) if (shared_index is not None and mem.workspace_id != workspace_id) else None
            is_shared = shared_prov is not None
            item_meta: Dict[str, Any] = {
                "memory_type": mem.memory_type,
                "status": mem.status,
                "confidence": _safe_confidence(mem.confidence),
                "workspace_id": None if (is_shared and shared_prov["source_workspace_id"] is None) else mem.workspace_id,
                "project_id": None if is_shared else mem.project_id,
                "is_shared": is_shared,
                "score_breakdown": {
                    "lexical": round(lex_norm, 6),
                    "vector": round(vec_norm, 6),
                    "graph": round(graph_norm, 6),
                    "temporal_factor": round(temporal_mult, 6),
                    "status_factor": round(status_mult, 6),
                    "final": final_score,
                },
            }
            if is_shared:
                item_meta["share_id"] = shared_prov["share_id"]
                item_meta["source_workspace_id"] = shared_prov["source_workspace_id"]
            if entry["graph_path"] is not None:
                item_meta["graph_path"] = entry["graph_path"]
            if entry["has_contradiction"]:
                item_meta["has_contradiction"] = True

            results.append(
                SearchResultItem(
                    id=mem.id,
                    type="memory",
                    title=f"[{mem.memory_type.upper()}] {mem.statement[:60]}",
                    content=mem.statement + (f" (Rationale: {mem.rationale})" if mem.rationale else ""),
                    score=final_score,
                    metadata=item_meta,
                    freshness=FreshnessMetadata(**freshness.to_metadata_dict()),
                )
            )

        # Deterministic ranking and tie-breaking
        results.sort(key=lambda item: (-item.score, item.id))
        return results[:limit]


retrieval_engine = HybridRetrievalEngine()
