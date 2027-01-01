"""SMRITI Stage 3 — Explicit Cross-Workspace Sharing & Selective Subgraph Publishing.

Provides:
- Owner-authorized, revocable, optionally expiring read-only workspace shares.
- Strict explicit allowlists for both memories (`workspace_share_items`) and
  relationship edges (`workspace_share_edges`, requiring both endpoints published).
- No automatic sharing, no implicit traversal into unshared nodes, no re-sharing.
- Privacy-preserving provenance (source_workspace_id redacted unless explicitly enabled).
- Full audit logging using existing `audit_logs` (never logging memory contents or secrets).
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from sqlalchemy.orm import Session

from smriti.auth import record_independent_audit_event
from smriti.models import (
    AuditLog,
    Memory,
    RelationshipEdge,
    Workspace,
    WorkspaceShare,
    WorkspaceShareEdge,
    WorkspaceShareItem,
)
from smriti.temporal import ensure_utc


class SharingError(Exception):
    """Base error for cross-workspace sharing operations."""


class ShareNotFoundError(SharingError):
    """Raised uniformly when a share or source resource does not exist or is inaccessible."""


class ShareValidationError(SharingError):
    """Raised when share creation parameters violate isolation or allowlist constraints."""


@dataclass(frozen=True)
class SharedWorkspaceIndex:
    """Active shared memory and edge allowlists resolved live for a destination workspace."""

    memory_to_share: Dict[str, WorkspaceShare] = field(default_factory=dict)
    allowed_edges: List[Tuple[RelationshipEdge, WorkspaceShare]] = field(default_factory=list)

    @property
    def memory_ids(self) -> Set[str]:
        return set(self.memory_to_share.keys())

    def provenance_for(self, memory_id: str) -> Optional[Dict[str, Any]]:
        share = self.memory_to_share.get(memory_id)
        if share is None:
            return None
        return {
            "is_shared": True,
            "share_id": share.id,
            "permission": share.permission,
            "source_workspace_id": share.source_workspace_id if share.expose_source_workspace_id else None,
        }


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_id_list(raw_ids: Optional[Iterable[str]], field_name: str, allow_empty: bool = False) -> List[str]:
    if raw_ids is None:
        if allow_empty:
            return []
        raise ShareValidationError(f"{field_name} must be explicitly specified.")
    cleaned: List[str] = []
    seen: Set[str] = set()
    for item in raw_ids:
        if not isinstance(item, str) or not item.strip():
            raise ShareValidationError(f"{field_name} must contain non-empty string IDs.")
        val = item.strip()
        if val not in seen:
            seen.add(val)
            cleaned.append(val)
    if not cleaned and not allow_empty:
        raise ShareValidationError(f"{field_name} must contain at least one ID.")
    return cleaned


def _audit_share_denied(
    reason: str,
    entity_type: str,
    entity_id: str,
    actor_user_id: Optional[str],
    credential_id: Optional[str],
    workspace_id: Optional[str] = None,
    session_factory: Optional[Callable[[], Session]] = None,
) -> None:
    record_independent_audit_event(
        action="share_access_denied",
        entity_type=entity_type,
        entity_id=entity_id,
        details={
            "reason": reason,
            "workspace_id": workspace_id,
            "source": "sharing",
        },
        actor_user_id=actor_user_id,
        credential_id=credential_id,
        session_factory=session_factory,
        rate_limit_subject=f"share:{actor_user_id or 'anon'}:{entity_id}",
    )


def create_share(
    db: Session,
    actor_user_id: str,
    source_workspace_id: str,
    target_workspace_id: str,
    label: str,
    memory_ids: Iterable[str],
    edge_ids: Optional[Iterable[str]] = None,
    expires_at: Optional[datetime] = None,
    expose_source_workspace_id: bool = False,
    credential_id: Optional[str] = None,
    audit_session_factory: Optional[Callable[[], Session]] = None,
) -> WorkspaceShare:
    """Create an explicit, revocable read-only share from an owned source workspace.

    Strict checks:
    - Actor must own `source_workspace_id`.
    - `target_workspace_id` must exist and differ from `source_workspace_id`.
    - Every `memory_id` must belong strictly to `source_workspace_id` and not be forgotten
      (prevents re-sharing memories borrowed from another workspace).
    - Every `edge_id` must belong strictly to `source_workspace_id`, connect memory nodes,
      and have BOTH endpoints inside the explicitly published `memory_ids`.
    """
    clean_label = (label or "").strip()
    if not clean_label or len(clean_label) > 128:
        raise ShareValidationError("Share label must be a non-empty string up to 128 characters.")

    if not source_workspace_id or not target_workspace_id:
        raise ShareValidationError("Both source_workspace_id and target_workspace_id are required.")
    if source_workspace_id == target_workspace_id:
        raise ShareValidationError("Cannot share a workspace with itself.")

    src_ws = (
        db.query(Workspace)
        .filter(Workspace.id == source_workspace_id, Workspace.user_id == actor_user_id)
        .first()
    )
    if not src_ws:
        _audit_share_denied(
            "unauthorized_source_workspace",
            "workspace",
            source_workspace_id,
            actor_user_id,
            credential_id,
            workspace_id=source_workspace_id,
            session_factory=audit_session_factory,
        )
        raise ShareNotFoundError(f"Workspace '{source_workspace_id}' not found.")

    dst_ws = db.query(Workspace).filter(Workspace.id == target_workspace_id).first()
    if not dst_ws:
        raise ShareValidationError(f"Destination workspace '{target_workspace_id}' does not exist.")

    norm_expiry: Optional[datetime] = None
    if expires_at is not None:
        if expires_at.tzinfo is None:
            raise ShareValidationError("expires_at must be a timezone-aware UTC datetime.")
        norm_expiry = expires_at.astimezone(timezone.utc)
        if norm_expiry <= _utcnow():
            raise ShareValidationError("expires_at must be in the future.")

    norm_mem_ids = _normalize_id_list(memory_ids, "memory_ids", allow_empty=False)
    mem_rows = (
        db.query(Memory.id)
        .filter(
            Memory.id.in_(norm_mem_ids),
            Memory.workspace_id == source_workspace_id,
            Memory.status != "forgotten",
        )
        .all()
    )
    valid_mem_set = {row[0] for row in mem_rows}
    if valid_mem_set != set(norm_mem_ids):
        _audit_share_denied(
            "invalid_or_unowned_memory_selection",
            "workspace",
            source_workspace_id,
            actor_user_id,
            credential_id,
            workspace_id=source_workspace_id,
            session_factory=audit_session_factory,
        )
        raise ShareValidationError(
            "All shared memory_ids must exist in the source workspace, be owned by it, and not be forgotten."
        )

    norm_edge_ids = _normalize_id_list(edge_ids, "edge_ids", allow_empty=True)
    if norm_edge_ids:
        edge_rows = (
            db.query(RelationshipEdge)
            .filter(
                RelationshipEdge.id.in_(norm_edge_ids),
                RelationshipEdge.workspace_id == source_workspace_id,
            )
            .all()
        )
        if len(edge_rows) != len(norm_edge_ids):
            raise ShareValidationError(
                "All shared edge_ids must exist and belong to the source workspace."
            )
        for edge in edge_rows:
            if (
                edge.source_type != "memory"
                or edge.target_type != "memory"
                or edge.source_id not in valid_mem_set
                or edge.target_id not in valid_mem_set
            ):
                raise ShareValidationError(
                    "Shared relationship edges must connect two explicitly published memories in this share."
                )

    share = WorkspaceShare(
        source_workspace_id=source_workspace_id,
        target_workspace_id=target_workspace_id,
        created_by_user_id=actor_user_id,
        label=clean_label,
        permission="read",
        expose_source_workspace_id=bool(expose_source_workspace_id),
        expires_at=norm_expiry,
    )
    db.add(share)
    db.flush()

    for mid in norm_mem_ids:
        db.add(WorkspaceShareItem(share_id=share.id, memory_id=mid))
    for eid in norm_edge_ids:
        db.add(WorkspaceShareEdge(share_id=share.id, edge_id=eid))

    db.add(
        AuditLog(
            entity_type="workspace_share",
            entity_id=share.id,
            action="share_created",
            actor_user_id=actor_user_id,
            credential_id=credential_id,
            details={
                "source_workspace_id": source_workspace_id,
                "target_workspace_id": target_workspace_id,
                "label": clean_label,
                "memory_count": len(norm_mem_ids),
                "edge_count": len(norm_edge_ids),
                "has_expiration": norm_expiry is not None,
                "expose_source_workspace_id": bool(expose_source_workspace_id),
            },
        )
    )
    db.commit()
    db.refresh(share)
    return share


def revoke_share(
    db: Session,
    share_id: str,
    actor_user_id: str,
    credential_id: Optional[str] = None,
    audit_session_factory: Optional[Callable[[], Session]] = None,
) -> WorkspaceShare:
    """Revoke a share immediately. Only the source workspace owner may revoke."""
    share = (
        db.query(WorkspaceShare)
        .join(Workspace, WorkspaceShare.source_workspace_id == Workspace.id)
        .filter(WorkspaceShare.id == share_id, Workspace.user_id == actor_user_id)
        .first()
    )
    if not share:
        _audit_share_denied(
            "unauthorized_revoke",
            "workspace_share",
            share_id,
            actor_user_id,
            credential_id,
            session_factory=audit_session_factory,
        )
        raise ShareNotFoundError(f"Share '{share_id}' not found.")

    if share.revoked_at is None:
        share.revoked_at = _utcnow()
        db.add(
            AuditLog(
                entity_type="workspace_share",
                entity_id=share.id,
                action="share_revoked",
                actor_user_id=actor_user_id,
                credential_id=credential_id,
                details={
                    "source_workspace_id": share.source_workspace_id,
                    "target_workspace_id": share.target_workspace_id,
                    "label": share.label,
                },
            )
        )
        db.commit()
        db.refresh(share)
    return share


def _is_share_active(share: WorkspaceShare, now_utc: datetime) -> bool:
    if share.revoked_at is not None:
        return False
    if share.expires_at is not None and ensure_utc(share.expires_at) <= now_utc:
        return False
    return True


def list_outgoing_shares(db: Session, source_workspace_id: str, actor_user_id: str) -> List[WorkspaceShare]:
    ws = db.query(Workspace).filter(Workspace.id == source_workspace_id, Workspace.user_id == actor_user_id).first()
    if not ws:
        raise ShareNotFoundError(f"Workspace '{source_workspace_id}' not found.")
    return (
        db.query(WorkspaceShare)
        .filter(WorkspaceShare.source_workspace_id == source_workspace_id)
        .order_by(WorkspaceShare.created_at.asc(), WorkspaceShare.id.asc())
        .all()
    )


def list_incoming_shares(
    db: Session,
    target_workspace_id: str,
    actor_user_id: str,
    active_only: bool = True,
    now: Optional[datetime] = None,
) -> List[WorkspaceShare]:
    ws = db.query(Workspace).filter(Workspace.id == target_workspace_id, Workspace.user_id == actor_user_id).first()
    if not ws:
        raise ShareNotFoundError(f"Workspace '{target_workspace_id}' not found.")
    now_utc = ensure_utc(now) or _utcnow()
    rows = (
        db.query(WorkspaceShare)
        .filter(WorkspaceShare.target_workspace_id == target_workspace_id)
        .order_by(WorkspaceShare.created_at.asc(), WorkspaceShare.id.asc())
        .all()
    )
    if active_only:
        rows = [s for s in rows if _is_share_active(s, now_utc)]
    return rows


def get_active_shared_index(
    db: Session,
    target_workspace_id: str,
    now: Optional[datetime] = None,
) -> SharedWorkspaceIndex:
    """Resolve active (non-revoked, unexpired) shared memory and edge allowlists in batched queries.

    Zero caching: revocation and expiration take effect immediately on the next call.
    """
    now_utc = ensure_utc(now) or _utcnow()
    shares = (
        db.query(WorkspaceShare)
        .filter(
            WorkspaceShare.target_workspace_id == target_workspace_id,
            WorkspaceShare.revoked_at.is_(None),
        )
        .order_by(WorkspaceShare.created_at.asc(), WorkspaceShare.id.asc())
        .all()
    )
    active_shares = {s.id: s for s in shares if _is_share_active(s, now_utc)}
    if not active_shares:
        return SharedWorkspaceIndex()

    active_share_ids = list(active_shares.keys())

    # Batch-load allowed memories ensuring each still exists in its share's source workspace and isn't forgotten
    item_rows = (
        db.query(WorkspaceShareItem.share_id, Memory.id, Memory.workspace_id)
        .join(Memory, WorkspaceShareItem.memory_id == Memory.id)
        .filter(
            WorkspaceShareItem.share_id.in_(active_share_ids),
            Memory.status != "forgotten",
        )
        .all()
    )
    memory_to_share: Dict[str, WorkspaceShare] = {}
    share_mem_sets: Dict[str, Set[str]] = {sid: set() for sid in active_share_ids}
    for sid, mid, m_ws_id in item_rows:
        share = active_shares.get(sid)
        if share is None or m_ws_id != share.source_workspace_id:
            continue
        share_mem_sets[sid].add(mid)
        if mid not in memory_to_share:
            memory_to_share[mid] = share

    # Batch-load allowed edges strictly requiring BOTH endpoints inside the same share's active memory set
    edge_rows = (
        db.query(WorkspaceShareEdge.share_id, RelationshipEdge)
        .join(RelationshipEdge, WorkspaceShareEdge.edge_id == RelationshipEdge.id)
        .filter(WorkspaceShareEdge.share_id.in_(active_share_ids))
        .order_by(RelationshipEdge.id.asc())
        .all()
    )
    allowed_edges: List[Tuple[RelationshipEdge, WorkspaceShare]] = []
    for sid, edge in edge_rows:
        share = active_shares.get(sid)
        if share is None:
            continue
        if (
            edge.workspace_id == share.source_workspace_id
            and edge.source_type == "memory"
            and edge.target_type == "memory"
            and edge.source_id in share_mem_sets[sid]
            and edge.target_id in share_mem_sets[sid]
        ):
            allowed_edges.append((edge, share))

    return SharedWorkspaceIndex(memory_to_share=memory_to_share, allowed_edges=allowed_edges)


def get_share_subgraph_payload(
    db: Session,
    share_id: str,
    target_workspace_id: str,
    actor_user_id: str,
    credential_id: Optional[str] = None,
    now: Optional[datetime] = None,
    audit_session_factory: Optional[Callable[[], Session]] = None,
) -> Dict[str, Any]:
    """Return strictly allowlisted memories and edges for an active share targeting an owned workspace."""
    now_utc = ensure_utc(now) or _utcnow()
    share = (
        db.query(WorkspaceShare)
        .filter(
            WorkspaceShare.id == share_id,
            WorkspaceShare.target_workspace_id == target_workspace_id,
        )
        .first()
    )
    if not share:
        raise ShareNotFoundError(f"Share '{share_id}' not found.")
    if not _is_share_active(share, now_utc):
        reason = "share_revoked" if share.revoked_at is not None else "share_expired"
        _audit_share_denied(
            reason,
            "workspace_share",
            share.id,
            actor_user_id,
            credential_id,
            workspace_id=target_workspace_id,
            session_factory=audit_session_factory,
        )
        raise ShareNotFoundError(f"Share '{share_id}' not found.")

    mem_rows = (
        db.query(Memory)
        .join(WorkspaceShareItem, WorkspaceShareItem.memory_id == Memory.id)
        .filter(
            WorkspaceShareItem.share_id == share.id,
            Memory.workspace_id == share.source_workspace_id,
            Memory.status != "forgotten",
        )
        .order_by(Memory.id.asc())
        .all()
    )
    mem_ids = {m.id for m in mem_rows}

    edge_rows = (
        db.query(RelationshipEdge)
        .join(WorkspaceShareEdge, WorkspaceShareEdge.edge_id == RelationshipEdge.id)
        .filter(
            WorkspaceShareEdge.share_id == share.id,
            RelationshipEdge.workspace_id == share.source_workspace_id,
        )
        .order_by(RelationshipEdge.id.asc())
        .all()
    )
    safe_edges = [
        e for e in edge_rows
        if e.source_type == "memory"
        and e.target_type == "memory"
        and e.source_id in mem_ids
        and e.target_id in mem_ids
    ]

    src_ws_meta = share.source_workspace_id if share.expose_source_workspace_id else None
    return {
        "share_id": share.id,
        "label": share.label,
        "permission": share.permission,
        "source_workspace_id": src_ws_meta,
        "memories": [
            {
                "id": m.id,
                "memory_type": m.memory_type,
                "statement": m.statement,
                "rationale": m.rationale,
                "status": m.status,
                "confidence": m.confidence,
                "is_shared": True,
                "share_id": share.id,
                "source_workspace_id": src_ws_meta,
            }
            for m in mem_rows
        ],
        "edges": [
            {
                "id": e.id,
                "source_id": e.source_id,
                "target_id": e.target_id,
                "relation": e.relation,
                "properties": e.properties or {},
            }
            for e in safe_edges
        ],
    }
