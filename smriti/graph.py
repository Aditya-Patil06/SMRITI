from collections import defaultdict
from dataclasses import dataclass, field
import networkx as nx
from typing import Dict, Any, Iterable, List, Mapping, Optional, Set, Tuple
from sqlalchemy import and_, or_, text
from sqlalchemy.orm import Session
from smriti.models import RelationshipEdge, Memory, Project, Conversation, Task
from smriti.schemas import GraphData, GraphNode, GraphEdge

MAX_GRAPH_HOPS = 5
MAX_CONFIGURABLE_HOPS = 3
DEFAULT_GRAPH_HOPS = 1
DEFAULT_GRAPH_FANOUT = 50
MAX_GRAPH_FRONTIER = 200
MAX_GRAPH_RESULTS = 100
DEFAULT_HOP_DECAY = 0.6
DEFAULT_RELATION_WEIGHT = 0.50

CONTRADICTORY_RELATIONS = frozenset({"CONTRADICTS", "CONFLICTS_WITH"})
SUPERSESSION_RELATIONS = frozenset({"SUPERSEDES"})


def _default_relation_weights() -> Dict[str, float]:
    return {
        "HAS_SOLUTION": 1.00,
        "DEPENDS_ON": 0.90,
        "SUPPORTS": 0.90,
        "DERIVED_FROM": 0.85,
        "CONTINUES": 0.80,
        "RELATED_TO": 0.70,
        "RELATES_TO": 0.70,
        "CONFIRMED_BY": 0.65,
        "COEXISTS_WITH": 0.60,
        "MENTIONS": 0.45,
        "DISCUSSES": 0.45,
        "BELONGS_TO": 0.35,
        "CONTAINS": 0.35,
        # Contradictory relations are flagged in metadata, never blindly treated as supporting evidence.
        "CONTRADICTS": 0.00,
        "CONFLICTS_WITH": 0.00,
        # Supersession respects supersession semantics rather than boosting stale memories.
        "SUPERSEDES": 0.00,
    }


@dataclass(frozen=True)
class RelationGraphPolicy:
    """Configurable relation weights, hop attenuation, and fanout limits for multi-hop traversal."""

    relation_weights: Mapping[str, float] = field(default_factory=_default_relation_weights)
    default_weight: float = DEFAULT_RELATION_WEIGHT
    hop_decay: float = DEFAULT_HOP_DECAY
    max_fanout: int = DEFAULT_GRAPH_FANOUT

    def weight_for(self, relation: Optional[str]) -> float:
        key = (relation or "").strip().upper()
        if not key:
            return self.default_weight
        return max(0.0, float(self.relation_weights.get(key, self.default_weight)))


DEFAULT_RELATION_GRAPH_POLICY = RelationGraphPolicy()


@dataclass(frozen=True)
class GraphPathHit:
    """A memory reached via bounded, isolated, relation-aware multi-hop traversal."""

    memory_id: str
    source_node_id: str
    min_hop: int
    best_relation: str
    path: Tuple[str, ...]
    relations: Tuple[str, ...]
    score: float
    is_contradictory: bool = False
    is_supersession: bool = False

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "source_node_id": self.source_node_id,
            "hops": self.min_hop,
            "relation": self.best_relation,
            "path": list(self.path),
            "relations": list(self.relations),
            "graph_score": round(self.score, 6),
            "is_contradictory": self.is_contradictory,
            "is_supersession": self.is_supersession,
        }


def _normalize_relation(relation: Optional[str]) -> str:
    return (relation or "RELATED_TO").strip().upper() or "RELATED_TO"


class KnowledgeGraphService:
    """Manages DB-native workspace-scoped graph traversal and optional NetworkX UI graph projection."""

    def __init__(self):
        self.graph = nx.MultiDiGraph()

    def sync_from_db(self, db: Session, workspace_id: Optional[str] = None):
        """Rebuild or sync the in-memory NetworkX graph from database records."""
        self.graph.clear()

        # 1. Projects
        proj_q = db.query(Project)
        if workspace_id is not None:
            proj_q = proj_q.filter(Project.workspace_id == workspace_id)
        for p in proj_q.all():
            self.graph.add_node(
                f"project:{p.id}",
                node_type="project",
                label=p.name,
                status=p.status,
                id=p.id,
                workspace_id=p.workspace_id
            )

        # 2. Memories
        mem_q = db.query(Memory).filter(Memory.status != "forgotten")
        if workspace_id is not None:
            mem_q = mem_q.filter(Memory.workspace_id == workspace_id)
        for m in mem_q.all():
            self.graph.add_node(
                f"memory:{m.id}",
                node_type="memory",
                label=f"[{m.memory_type}] {m.statement[:40]}...",
                full_statement=m.statement,
                memory_type=m.memory_type,
                status=m.status,
                id=m.id,
                workspace_id=m.workspace_id,
                project_id=m.project_id
            )
            if m.project_id:
                self.graph.add_edge(
                    f"memory:{m.id}",
                    f"project:{m.project_id}",
                    relation="BELONGS_TO",
                    id=f"edge_m_p_{m.id}"
                )

        # 3. Tasks (workspace-scoped when workspace_id is supplied)
        if workspace_id is not None:
            task_rows = (
                db.query(Task, Project.workspace_id)
                .join(Project, Task.project_id == Project.id)
                .filter(Project.workspace_id == workspace_id)
                .all()
            )
            tasks_with_ws = [(t, ws_id) for t, ws_id in task_rows]
        else:
            tasks_with_ws = [
                (t, t.project.workspace_id if t.project else None)
                for t in db.query(Task).all()
            ]
        for t, task_ws_id in tasks_with_ws:
            self.graph.add_node(
                f"task:{t.id}",
                node_type="task",
                label=t.title,
                status=t.status,
                id=t.id,
                project_id=t.project_id,
                workspace_id=task_ws_id
            )
            self.graph.add_edge(
                f"project:{t.project_id}",
                f"task:{t.id}",
                relation="CONTAINS",
                id=f"edge_p_t_{t.id}"
            )

        # 4. Explicit edges from DB (strictly excluding NULL and other workspaces when scoped)
        edge_q = db.query(RelationshipEdge)
        if workspace_id is not None:
            edge_q = edge_q.filter(RelationshipEdge.workspace_id == workspace_id)
        typed_scoped_prefixes = ("memory", "project", "task")
        for e in edge_q.all():
            u = f"{e.source_type}:{e.source_id}"
            v = f"{e.target_type}:{e.target_id}"
            if workspace_id is not None:
                # Prevent NetworkX add_edge() from auto-creating out-of-scope or dangling typed nodes
                if e.source_type in typed_scoped_prefixes and u not in self.graph:
                    continue
                if e.target_type in typed_scoped_prefixes and v not in self.graph:
                    continue
            self.graph.add_edge(u, v, relation=e.relation, id=e.id, properties=e.properties or {})

    def add_edge(
        self,
        db: Session,
        source_type: str,
        source_id: str,
        relation: str,
        target_type: str,
        target_id: str,
        properties: Dict[str, Any] = None,
        workspace_id: Optional[str] = None,
    ) -> RelationshipEdge:
        edge_record = RelationshipEdge(
            workspace_id=workspace_id,
            source_type=source_type,
            source_id=source_id,
            relation=relation,
            target_type=target_type,
            target_id=target_id,
            properties=properties or {}
        )
        db.add(edge_record)
        db.commit()
        db.refresh(edge_record)

        u = f"{source_type}:{source_id}"
        v = f"{target_type}:{target_id}"
        self.graph.add_edge(u, v, relation=relation, id=edge_record.id, properties=properties or {})
        return edge_record

    def get_subgraph(self, center_node: Optional[str] = None, depth: int = 2) -> GraphData:
        """Return nodes and edges in serialized graph format for the UI."""
        nodes: List[GraphNode] = []
        edges: List[GraphEdge] = []

        if center_node and self.graph.has_node(center_node):
            sub_nodes = set([center_node])
            frontier = set([center_node])
            for _ in range(depth):
                next_frontier = set()
                for n in frontier:
                    next_frontier.update(self.graph.neighbors(n))
                    next_frontier.update(self.graph.predecessors(n))
                sub_nodes.update(next_frontier)
                frontier = next_frontier
            view_graph = self.graph.subgraph(sub_nodes)
        else:
            view_graph = self.graph

        for n, data in view_graph.nodes(data=True):
            nodes.append(GraphNode(
                id=n,
                label=data.get("label", n),
                node_type=data.get("node_type", "entity"),
                properties={k: v for k, v in data.items() if k not in ["label", "node_type"]}
            ))

        for u, v, key, data in view_graph.edges(keys=True, data=True):
            edges.append(GraphEdge(
                id=str(data.get("id", f"{u}_{v}_{key}")),
                source=u,
                target=v,
                relation=data.get("relation", "RELATED_TO"),
                properties=data.get("properties", {})
            ))

        return GraphData(nodes=nodes, edges=edges)

    def find_connected_memories(
        self,
        node_id: str,
        max_hops: int = 2,
        workspace_id: Optional[str] = None,
        project_id: Optional[str] = None
    ) -> List[str]:
        """Find memory IDs connected to a given node within workspace/project scope boundaries."""
        if not self.graph.has_node(node_id):
            return []
        
        visited = set([node_id])
        frontier = set([node_id])
        memory_ids = []

        for _ in range(max_hops):
            next_frontier = set()
            for n in frontier:
                neighbors = list(self.graph.neighbors(n)) + list(self.graph.predecessors(n))
                for nbr in neighbors:
                    if nbr not in visited:
                        visited.add(nbr)
                        nbr_data = self.graph.nodes[nbr]
                        # Scope validation during traversal
                        if workspace_id and nbr_data.get("node_type") == "task":
                            if nbr_data.get("workspace_id") != workspace_id:
                                continue
                        elif workspace_id and nbr_data.get("workspace_id") and nbr_data.get("workspace_id") != workspace_id:
                            continue
                        if project_id and nbr_data.get("project_id") and nbr_data.get("project_id") != project_id:
                            continue
                        next_frontier.add(nbr)
                        if nbr.startswith("memory:"):
                            # If it's a memory, ensure it strictly matches requested scope
                            if workspace_id and nbr_data.get("workspace_id") != workspace_id:
                                continue
                            if project_id and nbr_data.get("project_id") != project_id:
                                continue
                            memory_ids.append(nbr.replace("memory:", ""))
            frontier = next_frontier

        return memory_ids

    @staticmethod
    def _parse_node_id(node_id: str) -> Optional[Tuple[str, str]]:
        if not isinstance(node_id, str) or ":" not in node_id:
            return None
        node_type, raw_id = node_id.split(":", 1)
        if not node_type or not raw_id:
            return None
        return (node_type, raw_id)

    def _node_in_scope(
        self,
        db: Session,
        node_type: str,
        raw_id: str,
        workspace_id: Optional[str],
        project_id: Optional[str],
    ) -> bool:
        if node_type == "memory":
            q = db.query(Memory.id).filter(Memory.id == raw_id, Memory.status != "forgotten")
            if workspace_id is not None:
                q = q.filter(Memory.workspace_id == workspace_id)
            if project_id is not None:
                q = q.filter(Memory.project_id == project_id)
            return q.first() is not None
        if node_type == "project":
            q = db.query(Project.id).filter(Project.id == raw_id)
            if workspace_id is not None:
                q = q.filter(Project.workspace_id == workspace_id)
            if project_id is not None:
                q = q.filter(Project.id == project_id)
            return q.first() is not None
        if node_type == "task":
            q = db.query(Task.id).join(Project, Task.project_id == Project.id).filter(Task.id == raw_id)
            if workspace_id is not None:
                q = q.filter(Project.workspace_id == workspace_id)
            if project_id is not None:
                q = q.filter(Task.project_id == project_id)
            return q.first() is not None
        return True

    def _validate_candidates(
        self,
        db: Session,
        candidates: Set[Tuple[str, str]],
        workspace_id: Optional[str],
        project_id: Optional[str],
    ) -> Set[Tuple[str, str]]:
        """Batch-validate typed graph entities against workspace, project, and active status."""
        if not candidates:
            return set()

        by_type: Dict[str, List[str]] = defaultdict(list)
        for node_type, raw_id in candidates:
            by_type[node_type].append(raw_id)

        valid: Set[Tuple[str, str]] = set()

        mem_ids = by_type.pop("memory", [])
        if mem_ids:
            q = db.query(Memory.id).filter(Memory.id.in_(mem_ids), Memory.status != "forgotten")
            if workspace_id is not None:
                q = q.filter(Memory.workspace_id == workspace_id)
            if project_id is not None:
                q = q.filter(Memory.project_id == project_id)
            for (mid,) in q.all():
                valid.add(("memory", mid))

        proj_ids = by_type.pop("project", [])
        if proj_ids:
            q = db.query(Project.id).filter(Project.id.in_(proj_ids))
            if workspace_id is not None:
                q = q.filter(Project.workspace_id == workspace_id)
            if project_id is not None:
                q = q.filter(Project.id == project_id)
            for (pid,) in q.all():
                valid.add(("project", pid))

        task_ids = by_type.pop("task", [])
        if task_ids:
            q = db.query(Task.id).join(Project, Task.project_id == Project.id).filter(Task.id.in_(task_ids))
            if workspace_id is not None:
                q = q.filter(Project.workspace_id == workspace_id)
            if project_id is not None:
                q = q.filter(Task.project_id == project_id)
            for (tid,) in q.all():
                valid.add(("task", tid))

        # Non-entity/auxiliary types (e.g., message, conversation) were already filtered by
        # RelationshipEdge.workspace_id == workspace_id when scoped.
        for node_type, raw_ids in by_type.items():
            for raw_id in raw_ids:
                valid.add((node_type, raw_id))

        return valid

    def _collect_frontier_neighbors(
        self,
        db: Session,
        frontier_batch: List[Tuple[str, str]],
        workspace_id: Optional[str],
        project_id: Optional[str],
    ) -> Set[Tuple[str, str]]:
        """Collect 1-hop explicit and structural neighbors for a bounded frontier batch."""
        by_type: Dict[str, List[str]] = defaultdict(list)
        for node_type, raw_id in frontier_batch:
            by_type[node_type].append(raw_id)

        neighbors: Set[Tuple[str, str]] = set()

        # 1. Explicit persisted edges (strictly scoped; NULL workspace_id never matches == workspace_id)
        predicates = []
        for node_type, ids in by_type.items():
            predicates.append(
                and_(RelationshipEdge.source_type == node_type, RelationshipEdge.source_id.in_(ids))
            )
            predicates.append(
                and_(RelationshipEdge.target_type == node_type, RelationshipEdge.target_id.in_(ids))
            )
        if predicates:
            edge_q = db.query(
                RelationshipEdge.source_type,
                RelationshipEdge.source_id,
                RelationshipEdge.target_type,
                RelationshipEdge.target_id,
            )
            if workspace_id is not None:
                edge_q = edge_q.filter(RelationshipEdge.workspace_id == workspace_id)
            edge_q = edge_q.filter(or_(*predicates))
            for src_t, src_id, tgt_t, tgt_id in edge_q.all():
                neighbors.add((src_t, src_id))
                neighbors.add((tgt_t, tgt_id))

        # 2. Implicit structural edges matching sync_from_db(): memory <-> project <-> task
        mem_ids = by_type.get("memory", [])
        if mem_ids:
            q = db.query(Memory.project_id).filter(
                Memory.id.in_(mem_ids),
                Memory.project_id.isnot(None),
                Memory.status != "forgotten",
            )
            if workspace_id is not None:
                q = q.filter(Memory.workspace_id == workspace_id)
            if project_id is not None:
                q = q.filter(Memory.project_id == project_id)
            for (pid,) in q.distinct().all():
                neighbors.add(("project", pid))

        proj_ids = by_type.get("project", [])
        if proj_ids:
            mem_q = db.query(Memory.id).filter(
                Memory.project_id.in_(proj_ids),
                Memory.status != "forgotten",
            )
            if workspace_id is not None:
                mem_q = mem_q.filter(Memory.workspace_id == workspace_id)
            if project_id is not None:
                mem_q = mem_q.filter(Memory.project_id == project_id)
            for (mid,) in mem_q.all():
                neighbors.add(("memory", mid))

            task_q = db.query(Task.id).join(Project, Task.project_id == Project.id).filter(
                Task.project_id.in_(proj_ids)
            )
            if workspace_id is not None:
                task_q = task_q.filter(Project.workspace_id == workspace_id)
            if project_id is not None:
                task_q = task_q.filter(Task.project_id == project_id)
            for (tid,) in task_q.all():
                neighbors.add(("task", tid))

        task_ids = by_type.get("task", [])
        if task_ids:
            task_proj_q = db.query(Task.project_id).join(Project, Task.project_id == Project.id).filter(
                Task.id.in_(task_ids)
            )
            if workspace_id is not None:
                task_proj_q = task_proj_q.filter(Project.workspace_id == workspace_id)
            if project_id is not None:
                task_proj_q = task_proj_q.filter(Task.project_id == project_id)
            for (pid,) in task_proj_q.distinct().all():
                neighbors.add(("project", pid))

        return neighbors

    def find_connected_memories_db(
        self,
        db: Session,
        node_id: str,
        max_hops: int = 1,
        workspace_id: Optional[str] = None,
        project_id: Optional[str] = None,
        max_results: int = MAX_GRAPH_RESULTS,
    ) -> List[str]:
        """Traverse connected memories directly in SQL with strict workspace/project isolation.

        Enforces bounded hops, bounded frontier size, and bounded result count without
        rebuilding or consulting the process-local NetworkX graph.
        """
        start = self._parse_node_id(node_id)
        if start is None or max_hops <= 0 or max_results <= 0:
            return []

        start_type, start_id = start
        if not self._node_in_scope(db, start_type, start_id, workspace_id, project_id):
            return []

        bounded_hops = min(max_hops, MAX_GRAPH_HOPS)
        visited: Set[Tuple[str, str]] = {start}
        frontier: Set[Tuple[str, str]] = {start}
        memory_ids: List[str] = []

        for _ in range(bounded_hops):
            if not frontier or len(memory_ids) >= max_results:
                break

            batch = sorted(frontier)[:MAX_GRAPH_FRONTIER]
            raw_neighbors = self._collect_frontier_neighbors(db, batch, workspace_id, project_id)
            candidates = raw_neighbors - visited
            if not candidates:
                break

            # Mark all seen candidates visited to avoid re-querying invalid/dangling nodes
            visited.update(candidates)
            valid_neighbors = self._validate_candidates(db, candidates, workspace_id, project_id)
            frontier = valid_neighbors

            new_memories = sorted(raw_id for n_type, raw_id in valid_neighbors if n_type == "memory")
            for mid in new_memories:
                memory_ids.append(mid)
                if len(memory_ids) >= max_results:
                    break

        return memory_ids

    def _collect_frontier_relations(
        self,
        db: Session,
        frontier_batch: List[Tuple[str, str]],
        workspace_id: Optional[str],
        project_id: Optional[str],
        include_superseded: bool,
        allowed_relations: Optional[Set[str]],
        max_fanout: int,
    ) -> List[Tuple[Tuple[str, str], Tuple[str, str], str]]:
        """Collect directed traversal steps `(from_node, to_node, relation)` for a bounded frontier batch."""
        by_type: Dict[str, List[str]] = defaultdict(list)
        for node_type, raw_id in frontier_batch:
            by_type[node_type].append(raw_id)

        steps: List[Tuple[Tuple[str, str], Tuple[str, str], str]] = []
        per_node_count: Dict[Tuple[str, str], int] = defaultdict(int)

        def _append(src: Tuple[str, str], dst: Tuple[str, str], relation: str) -> None:
            rel_norm = _normalize_relation(relation)
            if allowed_relations is not None and rel_norm not in allowed_relations:
                return
            if not include_superseded and rel_norm in SUPERSESSION_RELATIONS:
                return
            if per_node_count[src] >= max_fanout:
                return
            per_node_count[src] += 1
            steps.append((src, dst, rel_norm))

        # 1. Explicit persisted edges (strictly workspace-scoped; NULL workspace_id never matches)
        predicates = []
        for node_type, ids in by_type.items():
            predicates.append(
                and_(RelationshipEdge.source_type == node_type, RelationshipEdge.source_id.in_(ids))
            )
            predicates.append(
                and_(RelationshipEdge.target_type == node_type, RelationshipEdge.target_id.in_(ids))
            )
        if predicates:
            edge_q = db.query(
                RelationshipEdge.source_type,
                RelationshipEdge.source_id,
                RelationshipEdge.relation,
                RelationshipEdge.target_type,
                RelationshipEdge.target_id,
            )
            if workspace_id is not None:
                edge_q = edge_q.filter(RelationshipEdge.workspace_id == workspace_id)
            edge_q = edge_q.filter(or_(*predicates)).order_by(RelationshipEdge.id.asc())
            frontier_set = set(frontier_batch)
            for src_t, src_id, rel, tgt_t, tgt_id in edge_q.all():
                u = (src_t, src_id)
                v = (tgt_t, tgt_id)
                if u in frontier_set:
                    _append(u, v, rel)
                if v in frontier_set:
                    _append(v, u, rel)

        # 2. Implicit structural edges matching sync_from_db(): memory <-> project <-> task
        mem_ids = by_type.get("memory", [])
        if mem_ids:
            q = db.query(Memory.id, Memory.project_id).filter(
                Memory.id.in_(mem_ids),
                Memory.project_id.isnot(None),
                Memory.status != "forgotten",
            )
            if not include_superseded:
                q = q.filter(Memory.status != "superseded")
            if workspace_id is not None:
                q = q.filter(Memory.workspace_id == workspace_id)
            if project_id is not None:
                q = q.filter(Memory.project_id == project_id)
            for mid, pid in q.order_by(Memory.id.asc()).all():
                _append(("memory", mid), ("project", pid), "BELONGS_TO")

        proj_ids = by_type.get("project", [])
        if proj_ids:
            mem_q = db.query(Memory.project_id, Memory.id).filter(
                Memory.project_id.in_(proj_ids),
                Memory.status != "forgotten",
            )
            if not include_superseded:
                mem_q = mem_q.filter(Memory.status != "superseded")
            if workspace_id is not None:
                mem_q = mem_q.filter(Memory.workspace_id == workspace_id)
            if project_id is not None:
                mem_q = mem_q.filter(Memory.project_id == project_id)
            for pid, mid in mem_q.order_by(Memory.project_id.asc(), Memory.id.asc()).all():
                _append(("project", pid), ("memory", mid), "BELONGS_TO")

            task_q = (
                db.query(Task.project_id, Task.id)
                .join(Project, Task.project_id == Project.id)
                .filter(Task.project_id.in_(proj_ids))
            )
            if workspace_id is not None:
                task_q = task_q.filter(Project.workspace_id == workspace_id)
            if project_id is not None:
                task_q = task_q.filter(Task.project_id == project_id)
            for pid, tid in task_q.order_by(Task.project_id.asc(), Task.id.asc()).all():
                _append(("project", pid), ("task", tid), "CONTAINS")

        task_ids = by_type.get("task", [])
        if task_ids:
            task_proj_q = (
                db.query(Task.id, Task.project_id)
                .join(Project, Task.project_id == Project.id)
                .filter(Task.id.in_(task_ids))
            )
            if workspace_id is not None:
                task_proj_q = task_proj_q.filter(Project.workspace_id == workspace_id)
            if project_id is not None:
                task_proj_q = task_proj_q.filter(Task.project_id == project_id)
            for tid, pid in task_proj_q.order_by(Task.id.asc()).all():
                _append(("task", tid), ("project", pid), "CONTAINS")

        return steps

    def _validate_candidates_with_status(
        self,
        db: Session,
        candidates: Set[Tuple[str, str]],
        workspace_id: Optional[str],
        project_id: Optional[str],
        include_superseded: bool,
    ) -> Set[Tuple[str, str]]:
        """Batch-validate typed nodes against workspace, project, forgotten, and supersession rules."""
        valid = self._validate_candidates(db, candidates, workspace_id, project_id)
        if include_superseded:
            return valid
        mem_ids = [raw_id for n_type, raw_id in valid if n_type == "memory"]
        if not mem_ids:
            return valid
        sup_rows = db.query(Memory.id).filter(
            Memory.id.in_(mem_ids),
            Memory.status == "superseded",
        ).all()
        sup_set = {("memory", mid) for (mid,) in sup_rows}
        return valid - sup_set

    def _traverse_pg_recursive_cte(
        self,
        db: Session,
        valid_seeds: List[Tuple[str, str]],
        max_hops: int,
        workspace_id: Optional[str],
        project_id: Optional[str],
        include_superseded: bool,
        allowed_relations: Optional[Set[str]],
        max_fanout: int,
        policy: RelationGraphPolicy,
    ) -> List[Tuple[Tuple[str, str], Tuple[str, ...], Tuple[str, ...]]]:
        """PostgreSQL-native WITH RECURSIVE traversal over explicit workspace-scoped edges.

        All candidate paths returned are subsequently validated node-by-node against
        workspace, project, forgotten, and supersession boundaries so no forged edge
        can ever leak or bridge across workspaces.
        """
        seed_keys = [f"{t}:{i}" for t, i in valid_seeds]
        row_cap = max(max_fanout * max(len(valid_seeds), 1) * max_hops * 4, MAX_GRAPH_FRONTIER * 2)
        ws_filter = "AND e.workspace_id = :ws_id" if workspace_id is not None else ""
        sup_filter = "" if include_superseded else "AND UPPER(COALESCE(e.relation, 'RELATED_TO')) <> 'SUPERSEDES'"

        params: Dict[str, Any] = {
            "seed_keys": seed_keys,
            "max_hops": max_hops,
            "row_cap": min(row_cap, 2000),
        }
        if workspace_id is not None:
            params["ws_id"] = workspace_id

        rel_filter = ""
        if allowed_relations is not None:
            params["allowed_rels"] = sorted(allowed_relations)
            rel_filter = "AND UPPER(COALESCE(e.relation, 'RELATED_TO')) = ANY(:allowed_rels)"

        cte_sql = text(
            f"""
            WITH RECURSIVE graph_edges AS (
                SELECT
                    (e.source_type || ':' || e.source_id) AS src_key,
                    (e.target_type || ':' || e.target_id) AS dst_key,
                    UPPER(COALESCE(e.relation, 'RELATED_TO')) AS rel
                FROM relationship_edges e
                WHERE 1=1 {ws_filter} {sup_filter} {rel_filter}
                UNION ALL
                SELECT
                    (e.target_type || ':' || e.target_id) AS src_key,
                    (e.source_type || ':' || e.source_id) AS dst_key,
                    UPPER(COALESCE(e.relation, 'RELATED_TO')) AS rel
                FROM relationship_edges e
                WHERE 1=1 {ws_filter} {sup_filter} {rel_filter}
            ),
            walk AS (
                SELECT
                    ge.src_key AS seed_key,
                    ge.dst_key AS curr_key,
                    1 AS hop,
                    ARRAY[ge.src_key, ge.dst_key] AS path,
                    ARRAY[ge.rel] AS rels
                FROM graph_edges ge
                WHERE ge.src_key = ANY(:seed_keys)
                  AND ge.dst_key <> ge.src_key
                UNION ALL
                SELECT
                    w.seed_key,
                    ge.dst_key AS curr_key,
                    w.hop + 1 AS hop,
                    w.path || ge.dst_key,
                    w.rels || ge.rel
                FROM walk w
                JOIN graph_edges ge ON ge.src_key = w.curr_key
                WHERE w.hop < :max_hops
                  AND NOT (ge.dst_key = ANY(w.path))
            )
            SELECT seed_key, path, rels
            FROM walk
            ORDER BY hop ASC, seed_key ASC, curr_key ASC
            LIMIT :row_cap
            """
        )

        rows = db.execute(cte_sql, params).fetchall()
        results: List[Tuple[Tuple[str, str], Tuple[str, ...], Tuple[str, ...]]] = []
        per_node_hop: Dict[Tuple[str, int], int] = defaultdict(int)
        for seed_key, path_arr, rels_arr in rows:
            parsed_seed = self._parse_node_id(seed_key)
            if parsed_seed is None or not path_arr or not rels_arr:
                continue
            hop = len(rels_arr)
            parent_key = path_arr[-2]
            if per_node_hop[(parent_key, hop)] >= max_fanout:
                continue
            per_node_hop[(parent_key, hop)] += 1
            results.append((parsed_seed, tuple(path_arr), tuple(rels_arr)))
        return results

    def find_connected_memories_weighted_db(
        self,
        db: Session,
        seed_node_ids: Iterable[str],
        max_hops: int = DEFAULT_GRAPH_HOPS,
        workspace_id: Optional[str] = None,
        project_id: Optional[str] = None,
        allowed_relations: Optional[Iterable[str]] = None,
        include_superseded: bool = False,
        max_fanout: Optional[int] = None,
        max_results: int = MAX_GRAPH_RESULTS,
        policy: Optional[RelationGraphPolicy] = None,
    ) -> List[GraphPathHit]:
        """Bounded, relation-aware multi-hop DB-native graph traversal.

        Uses a PostgreSQL recursive CTE for explicit edges on PostgreSQL (with structural
        memory <-> project <-> task support) and bounded batched BFS on SQLite. Enforces
        workspace/project isolation on every node in every returned path, prevents cycles,
        applies fanout limits, distinguishes contradictory and supersession relations, and
        deduplicates memories reached via multiple paths deterministically.
        """
        active_policy = policy or DEFAULT_RELATION_GRAPH_POLICY
        if max_hops <= 0 or max_results <= 0:
            return []

        bounded_hops = min(max_hops, MAX_GRAPH_HOPS)
        bounded_fanout = max(1, min(max_fanout or active_policy.max_fanout, MAX_GRAPH_FRONTIER))
        norm_allowed: Optional[Set[str]] = None
        if allowed_relations is not None:
            norm_allowed = {_normalize_relation(r) for r in allowed_relations if r}
            if not norm_allowed:
                return []

        parsed_seeds: List[Tuple[str, str]] = []
        seen_seeds: Set[Tuple[str, str]] = set()
        for raw in seed_node_ids:
            parsed = self._parse_node_id(raw)
            if parsed is not None and parsed not in seen_seeds:
                seen_seeds.add(parsed)
                parsed_seeds.append(parsed)
        if not parsed_seeds:
            return []

        valid_seed_set = self._validate_candidates_with_status(
            db, set(parsed_seeds), workspace_id, project_id, include_superseded
        )
        valid_seeds = sorted(valid_seed_set)
        if not valid_seeds:
            return []

        # Track best hit per target memory ID across all valid paths
        best_by_memory: Dict[str, GraphPathHit] = {}
        seed_node_strs = {f"{t}:{i}" for t, i in valid_seeds}

        def _consider_path(seed_node: Tuple[str, str], path: Tuple[str, ...], rels: Tuple[str, ...]) -> None:
            if not rels or len(path) < 2:
                return
            target_parsed = self._parse_node_id(path[-1])
            if target_parsed is None or target_parsed[0] != "memory":
                return
            if path[-1] in seed_node_strs:
                return

            hops = len(rels)
            is_contradictory = any(r in CONTRADICTORY_RELATIONS for r in rels)
            is_supersession = any(r in SUPERSESSION_RELATIONS for r in rels)
            if is_supersession and not include_superseded:
                return

            if is_contradictory or (is_supersession and not include_superseded):
                path_score = 0.0
            else:
                # Path score combines edge relation weights multiplied by hop attenuation
                edge_weights = [active_policy.weight_for(r) for r in rels]
                avg_weight = sum(edge_weights) / len(edge_weights)
                min_edge_weight = min(edge_weights)
                base_weight = min_edge_weight if min_edge_weight == 0.0 else avg_weight
                path_score = base_weight * (active_policy.hop_decay ** (hops - 1))

            candidate = GraphPathHit(
                memory_id=target_parsed[1],
                source_node_id=f"{seed_node[0]}:{seed_node[1]}",
                min_hop=hops,
                best_relation=rels[-1],
                path=path,
                relations=rels,
                score=path_score,
                is_contradictory=is_contradictory,
                is_supersession=is_supersession,
            )

            existing = best_by_memory.get(candidate.memory_id)
            if existing is None:
                best_by_memory[candidate.memory_id] = candidate
                return
            # Supporting paths always beat zero-score contradictory paths; otherwise higher score,
            # shorter hop count, and lexicographic path win deterministically.
            cand_rank = (not candidate.is_contradictory, candidate.score, -candidate.min_hop, candidate.path)
            exist_rank = (not existing.is_contradictory, existing.score, -existing.min_hop, existing.path)
            if (cand_rank[0], cand_rank[1], cand_rank[2]) > (exist_rank[0], exist_rank[1], exist_rank[2]) or (
                (cand_rank[0], cand_rank[1], cand_rank[2]) == (exist_rank[0], exist_rank[1], exist_rank[2])
                and candidate.path < existing.path
            ):
                best_by_memory[candidate.memory_id] = candidate

        bind = db.get_bind() if hasattr(db, "get_bind") else None
        dialect_name = bind.dialect.name if bind is not None else ""

        if dialect_name == "postgresql":
            raw_pg_paths = self._traverse_pg_recursive_cte(
                db=db,
                valid_seeds=valid_seeds,
                max_hops=bounded_hops,
                workspace_id=workspace_id,
                project_id=project_id,
                include_superseded=include_superseded,
                allowed_relations=norm_allowed,
                max_fanout=bounded_fanout,
                policy=active_policy,
            )
            all_nodes: Set[Tuple[str, str]] = set()
            for _, p_nodes, _ in raw_pg_paths:
                for node_str in p_nodes:
                    parsed = self._parse_node_id(node_str)
                    if parsed is not None:
                        all_nodes.add(parsed)
            valid_nodes = self._validate_candidates_with_status(
                db, all_nodes, workspace_id, project_id, include_superseded
            )
            valid_node_strs = {f"{t}:{i}" for t, i in valid_nodes}
            for seed_node, p_nodes, p_rels in raw_pg_paths:
                # Reject any path passing through an inaccessible/forgotten/cross-workspace node
                if all(ns in valid_node_strs for ns in p_nodes):
                    _consider_path(seed_node, p_nodes, p_rels)

        # Bounded iterative BFS covers SQLite fully and also adds structural
        # memory <-> project <-> task paths cleanly on PostgreSQL without duplicating explicit hits.
        if dialect_name != "postgresql" or (
            norm_allowed is None or bool(norm_allowed & {"BELONGS_TO", "CONTAINS"})
        ):
            # Map node -> list of (seed_node, path, rels) currently on frontier
            frontier: Dict[Tuple[str, str], Tuple[Tuple[str, str], Tuple[str, ...], Tuple[str, ...]]] = {
                s: (s, (f"{s[0]}:{s[1]}",), ()) for s in valid_seeds
            }
            visited_nodes: Set[Tuple[str, str]] = set(valid_seeds)

            for _ in range(bounded_hops):
                if not frontier:
                    break
                batch = sorted(frontier.keys())[:MAX_GRAPH_FRONTIER]
                if dialect_name == "postgresql":
                    # On PostgreSQL, explicit edges were already handled by the recursive CTE above.
                    steps = [
                        st for st in self._collect_frontier_relations(
                            db, batch, workspace_id, project_id, include_superseded,
                            allowed_relations={"BELONGS_TO", "CONTAINS"} if norm_allowed is None else (norm_allowed & {"BELONGS_TO", "CONTAINS"}),
                            max_fanout=bounded_fanout,
                        )
                    ]
                else:
                    steps = self._collect_frontier_relations(
                        db, batch, workspace_id, project_id, include_superseded,
                        allowed_relations=norm_allowed,
                        max_fanout=bounded_fanout,
                    )
                if not steps:
                    break

                candidates = {dst for _, dst, _ in steps}
                valid_dsts = self._validate_candidates_with_status(
                    db, candidates, workspace_id, project_id, include_superseded
                )
                next_frontier: Dict[Tuple[str, str], Tuple[Tuple[str, str], Tuple[str, ...], Tuple[str, ...]]] = {}
                for src, dst, rel in steps:
                    if dst not in valid_dsts:
                        continue
                    seed_node, src_path, src_rels = frontier[src]
                    dst_key = f"{dst[0]}:{dst[1]}"
                    if dst_key in src_path:
                        continue
                    new_path = src_path + (dst_key,)
                    new_rels = src_rels + (rel,)
                    _consider_path(seed_node, new_path, new_rels)
                    if dst not in visited_nodes:
                        has_contra = any(r in CONTRADICTORY_RELATIONS for r in new_rels)
                        if dst not in next_frontier:
                            next_frontier[dst] = (seed_node, new_path, new_rels)
                        else:
                            _, cur_path, cur_rels = next_frontier[dst]
                            cur_contra = any(r in CONTRADICTORY_RELATIONS for r in cur_rels)
                            if cur_contra and not has_contra:
                                next_frontier[dst] = (seed_node, new_path, new_rels)
                visited_nodes.update(next_frontier.keys())
                frontier = next_frontier

        ordered = sorted(
            best_by_memory.values(),
            key=lambda h: (h.is_contradictory, -h.score, h.min_hop, h.memory_id, h.path),
        )
        return ordered[:max_results]

graph_service = KnowledgeGraphService()
