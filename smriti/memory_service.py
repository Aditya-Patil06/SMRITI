"""SMRITI Stage 2 — Shared Provider-Agnostic Memory Application Service.

Centralizes read-only workspace, project, hybrid memory search, and portable context
assembly operations for all AI client adapters (ChatGPT Actions, MCP, future APIs).

Design principles:
- Zero provider-specific imports or transport assumptions (no FastAPI, no MCP SDK).
- Explicit database session ownership: every method accepts a caller-owned `Session`
  and never creates, commits, or closes it.
- Strict workspace and project ownership verification before retrieval or context build.
- Reuses existing `HybridRetrievalEngine`, `ContextEngine`, and Task 2.3 DB-native
  workspace-scoped graph traversal.
"""

from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import inspect
from sqlalchemy.orm import Session

import smriti.context_engine as context_module
from smriti.models import Memory, MemoryVersion, Project, Workspace, engine
import smriti.retrieval as retrieval_module
from smriti.schemas import PortableContextPackage, SearchResultItem

if TYPE_CHECKING:
    from smriti.auth import AuthContext

REQUIRED_SCHEMA_TABLES = ("users", "workspaces", "projects", "memories")
DEFAULT_SEARCH_LIMIT = 15
MIN_SEARCH_LIMIT = 1
MAX_SEARCH_LIMIT = 20


class MemoryServiceError(Exception):
    """Base domain error raised by MemoryService."""


class DatabaseNotInitializedError(MemoryServiceError):
    """Raised when required SMRITI database schema tables do not exist."""


class WorkspaceNotFoundError(MemoryServiceError):
    """Raised uniformly when a workspace does not exist, is unowned, or is outside credential scope."""


class ProjectNotFoundError(MemoryServiceError):
    """Raised uniformly when a project does not exist in workspace or is outside credential scope."""


class MemoryNotFoundError(MemoryServiceError):
    """Raised uniformly when a memory does not exist, is unowned, or is outside credential scope."""


class InsufficientScopeError(MemoryServiceError):
    """Raised when an authenticated credential lacks the required permission scope."""


class InvalidQueryError(MemoryServiceError):
    """Raised when query or pagination arguments violate service constraints."""


class MemoryService:
    """Transport- and provider-agnostic facade over SMRITI memory operations."""

    def __init__(self, retrieval=None, context=None) -> None:
        self._retrieval = retrieval
        self._context = context

    def _get_retrieval(self):
        return self._retrieval if self._retrieval is not None else retrieval_module.retrieval_engine

    def _get_context(self):
        return self._context if self._context is not None else context_module.context_engine

    @staticmethod
    def _resolve_user_and_scope(
        user_id: Optional[str],
        auth_context: Optional["AuthContext"],
        required_scope: Optional[str],
    ) -> str:
        """Resolve authoritative user_id and enforce scope when AuthContext is provided.

        When `auth_context` is supplied, its `user_id` is always authoritative (any caller-
        supplied `user_id` is ignored unless matching or omitted).
        """
        if auth_context is not None:
            if required_scope and not auth_context.has_scope(required_scope):
                raise InsufficientScopeError(
                    f"Credential lacks required scope '{required_scope}'."
                )
            return auth_context.user_id
        if not user_id:
            raise WorkspaceNotFoundError("User identity is required.")
        return user_id

    def check_database_initialized(self, db: Session) -> None:
        """Verify required schema tables exist without executing DDL or seeding data."""
        target_engine = db.get_bind() if hasattr(db, "get_bind") else engine
        insp = inspect(target_engine)
        missing_tables = [t for t in REQUIRED_SCHEMA_TABLES if not insp.has_table(t)]
        if missing_tables:
            raise DatabaseNotInitializedError(
                f"SMRITI database is not initialized (missing tables: {missing_tables})."
            )

    def verify_workspace(
        self,
        db: Session,
        workspace_id: str,
        user_id: str,
        auth_context: Optional["AuthContext"] = None,
    ) -> Workspace:
        """Return workspace only if it exists, is owned by user_id, and is allowed by auth_context."""
        effective_user_id = self._resolve_user_and_scope(user_id, auth_context, required_scope=None)
        if auth_context is not None and not auth_context.allows_workspace(workspace_id):
            raise WorkspaceNotFoundError(f"Workspace '{workspace_id}' not found.")
        workspace = (
            db.query(Workspace)
            .filter(Workspace.id == workspace_id, Workspace.user_id == effective_user_id)
            .first()
        )
        if not workspace:
            raise WorkspaceNotFoundError(f"Workspace '{workspace_id}' not found.")
        return workspace

    def verify_project(
        self,
        db: Session,
        project_id: str,
        workspace_id: str,
        auth_context: Optional["AuthContext"] = None,
    ) -> Project:
        """Return project only if it exists inside workspace_id and is allowed by auth_context."""
        if auth_context is not None and not auth_context.allows_project(project_id):
            raise ProjectNotFoundError(
                f"Project '{project_id}' not found in workspace '{workspace_id}'."
            )
        project = (
            db.query(Project)
            .filter(Project.id == project_id, Project.workspace_id == workspace_id)
            .first()
        )
        if not project:
            raise ProjectNotFoundError(
                f"Project '{project_id}' not found in workspace '{workspace_id}'."
            )
        return project

    def list_workspaces(
        self,
        db: Session,
        user_id: Optional[str] = None,
        auth_context: Optional["AuthContext"] = None,
    ) -> List[Workspace]:
        """List workspaces owned by the user (and within credential allowlist if restricted)."""
        effective_user_id = self._resolve_user_and_scope(user_id, auth_context, required_scope="read")
        query = db.query(Workspace).filter(Workspace.user_id == effective_user_id)
        if auth_context is not None and auth_context.allowed_workspace_ids is not None:
            query = query.filter(Workspace.id.in_(auth_context.allowed_workspace_ids))
        return query.order_by(Workspace.created_at.asc()).all()

    def list_projects(
        self,
        db: Session,
        workspace_id: str,
        user_id: Optional[str] = None,
        auth_context: Optional["AuthContext"] = None,
    ) -> List[Project]:
        """Verify workspace ownership and list projects allowed within that workspace."""
        effective_user_id = self._resolve_user_and_scope(user_id, auth_context, required_scope="read")
        self.verify_workspace(db, workspace_id, effective_user_id, auth_context=auth_context)
        query = db.query(Project).filter(Project.workspace_id == workspace_id)
        if auth_context is not None and auth_context.allowed_project_ids is not None:
            query = query.filter(Project.id.in_(auth_context.allowed_project_ids))
        return query.order_by(Project.created_at.asc()).all()

    def search_memories(
        self,
        db: Session,
        user_id: Optional[str],
        workspace_id: str,
        query: str,
        project_id: Optional[str] = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
        include_superseded: bool = False,
        auth_context: Optional["AuthContext"] = None,
        include_shared: bool = False,
    ) -> List[SearchResultItem]:
        """Verify scope ownership and execute hybrid retrieval (DB-native graph + lexical + vector)."""
        effective_user_id = self._resolve_user_and_scope(user_id, auth_context, required_scope="read")
        if include_shared and auth_context is not None and not auth_context.has_scope("read_shared"):
            raise InsufficientScopeError("Credential lacks required scope 'read_shared'.")
        if not isinstance(query, str) or not query.strip():
            raise InvalidQueryError("'query' must be a non-empty string.")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < MIN_SEARCH_LIMIT or limit > MAX_SEARCH_LIMIT:
            raise InvalidQueryError(
                f"'limit' must be an integer between {MIN_SEARCH_LIMIT} and {MAX_SEARCH_LIMIT}."
            )

        self.verify_workspace(db, workspace_id, effective_user_id, auth_context=auth_context)
        if project_id:
            self.verify_project(db, project_id, workspace_id, auth_context=auth_context)

        shared_index = None
        if include_shared:
            from smriti.sharing import get_active_shared_index
            shared_index = get_active_shared_index(db, workspace_id)

        # If credential is restricted to specific projects and caller omitted project_id,
        # filter owned-workspace results strictly to the allowed project set (shared items are
        # explicitly granted to target_workspace_id and remain distinguished via is_shared=True).
        project_allowlist = (
            auth_context.allowed_project_ids
            if (auth_context is not None and auth_context.allowed_project_ids is not None and not project_id)
            else None
        )
        fetch_limit = MAX_SEARCH_LIMIT if project_allowlist is not None else limit
        search_kwargs = {
            "db": db,
            "query": query.strip(),
            "workspace_id": workspace_id,
            "project_id": project_id,
            "limit": fetch_limit,
            "include_superseded": bool(include_superseded),
        }
        if shared_index is not None:
            search_kwargs["shared_index"] = shared_index
        hits = self._get_retrieval().search(**search_kwargs)
        if project_allowlist is not None:
            hits = [
                h for h in hits
                if h.metadata.get("is_shared") or h.metadata.get("project_id") in project_allowlist
            ][:limit]
        return hits

    def build_context_package(
        self,
        db: Session,
        user_id: Optional[str],
        workspace_id: str,
        query: str,
        project_id: Optional[str] = None,
        max_tokens_approx: int = 1500,
        auth_context: Optional["AuthContext"] = None,
        include_shared: bool = False,
    ) -> PortableContextPackage:
        """Verify scope ownership and assemble a portable, provider-agnostic context package."""
        effective_user_id = self._resolve_user_and_scope(user_id, auth_context, required_scope="read")
        if include_shared and auth_context is not None and not auth_context.has_scope("read_shared"):
            raise InsufficientScopeError("Credential lacks required scope 'read_shared'.")
        self.verify_workspace(db, workspace_id, effective_user_id, auth_context=auth_context)
        if project_id:
            self.verify_project(db, project_id, workspace_id, auth_context=auth_context)
        elif auth_context is not None and auth_context.allowed_project_ids is not None:
            # Project-restricted credentials must specify an allowed project_id for context synthesis
            # so workspace-wide context cannot include memories from restricted projects.
            raise ProjectNotFoundError(
                f"A permitted project_id is required in workspace '{workspace_id}'."
            )

        ctx_kwargs = {
            "db": db,
            "query": query,
            "workspace_id": workspace_id,
            "project_id": project_id,
            "max_tokens_approx": max_tokens_approx,
        }
        if include_shared:
            from smriti.sharing import get_active_shared_index
            ctx_kwargs["shared_index"] = get_active_shared_index(db, workspace_id)
        return self._get_context().build_context(**ctx_kwargs)

    def get_shared_memory(
        self,
        db: Session,
        memory_id: str,
        workspace_id: str,
        auth_context: Optional["AuthContext"] = None,
        user_id: Optional[str] = None,
    ) -> dict:
        """Fetch a single explicitly shared memory into an authorized destination workspace."""
        effective_user_id = self._resolve_user_and_scope(user_id, auth_context, required_scope="read")
        if auth_context is not None and not auth_context.has_scope("read_shared"):
            raise InsufficientScopeError("Credential lacks required scope 'read_shared'.")
        try:
            self.verify_workspace(db, workspace_id, effective_user_id, auth_context=auth_context)
        except WorkspaceNotFoundError as exc:
            raise MemoryNotFoundError(f"Shared memory '{memory_id}' not found.") from exc

        from smriti.sharing import get_active_shared_index
        shared_index = get_active_shared_index(db, workspace_id)
        prov = shared_index.provenance_for(memory_id)
        if prov is None:
            raise MemoryNotFoundError(f"Shared memory '{memory_id}' not found.")

        mem = db.query(Memory).filter(Memory.id == memory_id, Memory.status != "forgotten").first()
        if not mem:
            raise MemoryNotFoundError(f"Shared memory '{memory_id}' not found.")

        return {
            "id": mem.id,
            "memory_type": mem.memory_type,
            "statement": mem.statement,
            "rationale": mem.rationale,
            "status": mem.status,
            "confidence": mem.confidence,
            **prov,
        }

    def get_shared_subgraph(
        self,
        db: Session,
        share_id: str,
        workspace_id: str,
        auth_context: Optional["AuthContext"] = None,
        user_id: Optional[str] = None,
    ) -> dict:
        """Fetch an explicitly shared subgraph (allowlisted memories and edges only)."""
        effective_user_id = self._resolve_user_and_scope(user_id, auth_context, required_scope="read")
        if auth_context is not None and not auth_context.has_scope("read_shared"):
            raise InsufficientScopeError("Credential lacks required scope 'read_shared'.")
        from smriti.sharing import ShareNotFoundError, get_share_subgraph_payload
        try:
            self.verify_workspace(db, workspace_id, effective_user_id, auth_context=auth_context)
        except WorkspaceNotFoundError as exc:
            raise ShareNotFoundError(f"Share '{share_id}' not found.") from exc
        return get_share_subgraph_payload(
            db=db,
            share_id=share_id,
            target_workspace_id=workspace_id,
            actor_user_id=effective_user_id,
            credential_id=auth_context.credential_id if auth_context is not None else None,
        )

    def get_memory_versions(
        self,
        db: Session,
        memory_id: str,
        workspace_id: str,
        auth_context: Optional["AuthContext"] = None,
        user_id: Optional[str] = None,
    ) -> List[MemoryVersion]:
        """Return historical MemoryVersion rows in deterministic chronological order.

        Strictly read-only. Enforces AuthContext, `read` scope, workspace ownership,
        and project-level restrictions. Raises uniform MemoryNotFoundError for missing,
        unowned, or out-of-scope memories.
        """
        effective_user_id = self._resolve_user_and_scope(user_id, auth_context, required_scope="read")
        try:
            self.verify_workspace(db, workspace_id, effective_user_id, auth_context=auth_context)
        except WorkspaceNotFoundError as exc:
            raise MemoryNotFoundError(f"Memory '{memory_id}' not found in workspace '{workspace_id}'.") from exc

        mem = (
            db.query(Memory)
            .filter(Memory.id == memory_id, Memory.workspace_id == workspace_id)
            .first()
        )
        if not mem:
            raise MemoryNotFoundError(f"Memory '{memory_id}' not found in workspace '{workspace_id}'.")

        if auth_context is not None and auth_context.allowed_project_ids is not None:
            if not mem.project_id or not auth_context.allows_project(mem.project_id):
                raise MemoryNotFoundError(f"Memory '{memory_id}' not found in workspace '{workspace_id}'.")

        return (
            db.query(MemoryVersion)
            .filter(MemoryVersion.memory_id == mem.id)
            .order_by(
                MemoryVersion.version_number.asc(),
                MemoryVersion.created_at.asc(),
                MemoryVersion.id.asc(),
            )
            .all()
        )


memory_service = MemoryService()
