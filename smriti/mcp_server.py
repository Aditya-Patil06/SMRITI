"""SMRITI Phase 4.1 — Local Model Context Protocol (MCP) Server (Read-Only MVP).

Provides a local stdio MCP server for Claude Desktop and compatible MCP clients
to access SMRITI workspaces, projects, hybrid memory search, and synthesized context packages.
"""

import argparse
from contextlib import contextmanager
import logging
import os
import sys
from typing import Any, Dict, Generator, List, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import StrictBool, StrictInt, StrictStr
from sqlalchemy.orm import Session

from smriti.auth import (
    AuthContext,
    AuthenticationError,
    AuthorizationError,
    authenticate_bearer_token,
    is_db_credential_token,
    record_independent_audit_event,
    record_read_access_event,
)
from smriti.config import settings
from smriti.graph import graph_service
from smriti.memory_service import (
    DatabaseNotInitializedError,
    InsufficientScopeError,
    InvalidQueryError,
    MemoryNotFoundError,
    ProjectNotFoundError,
    WorkspaceNotFoundError,
    memory_service,
)
from smriti.models import Project, SessionLocal, User, Workspace, engine, init_db
from smriti.sharing import ShareNotFoundError
from smriti.vector_store import vector_store

# Configure standard error logging to keep stdout strictly for JSON-RPC MCP framing
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("smriti.mcp_server")

# Track server bootstrap state to avoid duplicate DB/index syncs
_bootstrap_completed = False


def check_database_initialized(db: Session) -> None:
    """Verify that required database schema tables exist before running read-only operations."""
    try:
        memory_service.check_database_initialized(db)
    except DatabaseNotInitializedError as exc:
        raise RuntimeError(
            f"{exc} Run 'python -m smriti.mcp_server --init-db' or the SMRITI API/migrations to prepare the database."
        ) from exc



def get_active_mcp_user_id(db: Session) -> Optional[str]:
    """Retrieve and validate the configured or default MCP user ID."""
    configured_user_id = os.getenv("SMRITI_MCP_USER_ID") or settings.mcp_user_id
    if configured_user_id:
        clean_user_id = configured_user_id.strip()
        if not clean_user_id:
            raise RuntimeError(
                "SMRITI_MCP_USER_ID is set but empty. Provide a valid user ID or leave unset."
            )
        user = db.query(User).filter(User.id == clean_user_id).first()
        if not user:
            raise RuntimeError(
                f"Configured SMRITI_MCP_USER_ID '{clean_user_id}' does not exist in the database."
            )
        return clean_user_id

    # If no explicit SMRITI_MCP_USER_ID is provided, inspect existing users
    all_users = db.query(User).all()
    if not all_users:
        raise RuntimeError(
            "SMRITI database has no registered users. "
            "Run administrative initialization ('python -m smriti.mcp_server --init-db') before starting the server."
        )
    if len(all_users) == 1:
        return all_users[0].id

    # Multiple users found and no SMRITI_MCP_USER_ID specified
    raise RuntimeError(
        f"Multiple users ({len(all_users)}) exist in the database. "
        "You must configure SMRITI_MCP_USER_ID to isolate the MCP session to a specific user."
    )


def bootstrap_server(allow_write_init: bool = False, rebuild_indices: bool = False) -> None:
    """Validate database readiness and sync in-memory graph.

    By default, ordinary MCP server startup is strictly read-only and will never execute DDL,
    seed users/workspaces, or rebuild persistent vector files.
    """
    global _bootstrap_completed
    if _bootstrap_completed:
        return

    if allow_write_init:
        logger.info("Executing administrative database initialization (--init-db)...")
        init_db()

    db: Session = SessionLocal()
    try:
        check_database_initialized(db)

        if rebuild_indices:
            logger.info("Rebuilding vector store indices from database (--rebuild-indices)...")
            vector_store.rebuild_from_db(db)

        # Graph retrieval is DB-native and workspace-scoped; no startup full-DB graph load required.
        _bootstrap_completed = True
        logger.info("SMRITI read-only startup verification completed successfully.")
    except Exception:
        logger.exception("Failed during SMRITI bootstrap")
        raise
    finally:
        db.close()


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Provide a transactional DB session with guaranteed cleanup."""
    bootstrap_server()
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def validate_string_identifier(
    value: Any,
    field_name: str,
    max_length: int = 255,
) -> str:
    """Validate and sanitize a required string identifier field."""
    if not isinstance(value, str):
        raise ToolError(f"Invalid input: '{field_name}' must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ToolError(f"Invalid input: '{field_name}' must be a non-empty string.")
    if len(cleaned) > max_length:
        raise ToolError(
            f"Invalid input: '{field_name}' exceeds maximum length of {max_length} characters."
        )
    return cleaned


def validate_optional_string(
    value: Optional[Any],
    field_name: str,
    max_length: int,
) -> Optional[str]:
    """Validate an optional string parameter, returning cleaned value or None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ToolError(f"Invalid input: '{field_name}' must be a string or null.")
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > max_length:
        raise ToolError(
            f"Invalid input: '{field_name}' exceeds maximum length of {max_length} characters."
        )
    return cleaned


def validate_limit(limit: Any) -> int:
    """Validate search memory limit parameter."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 20:
        raise ToolError("Invalid input: 'limit' must be an integer between 1 and 20.")
    return limit


def get_verified_workspace(db: Session, workspace_id: str) -> Workspace:
    """Look up a workspace by id and verify ownership by the active MCP user."""
    active_user_id = get_active_mcp_user_id(db)
    try:
        return memory_service.verify_workspace(db, workspace_id, active_user_id)
    except WorkspaceNotFoundError as exc:
        # Uniform safe error message for missing or unauthorized workspaces
        raise ToolError(f"Workspace not found: '{workspace_id}'") from exc


def get_verified_project(db: Session, project_id: str, workspace_id: str) -> Project:
    """Look up a project by id and verify it belongs to workspace_id."""
    try:
        return memory_service.verify_project(db, project_id, workspace_id)
    except ProjectNotFoundError as exc:
        raise ToolError(str(exc)) from exc


def _is_read_audit_enabled() -> bool:
    raw = os.getenv("SMRITI_AUDIT_READ_ACCESS")
    if raw is not None:
        return raw.strip().lower() == "true"
    return bool(settings.audit_read_access)


def _audit_mcp_authz_denied(
    auth_ctx: Optional[AuthContext],
    reason: str,
    resource_type: str,
    resource_id: str,
) -> None:
    if auth_ctx is None:
        return
    record_independent_audit_event(
        action="authz_denied",
        entity_type=resource_type,
        entity_id=resource_id,
        details={
            "reason": reason,
            "key_prefix": auth_ctx.key_prefix,
            "source": "mcp_server",
        },
        actor_user_id=auth_ctx.user_id,
        credential_id=auth_ctx.credential_id,
        session_factory=SessionLocal,
        rate_limit_subject=f"mcp:{auth_ctx.credential_id or auth_ctx.user_id}:{resource_id}",
    )


def resolve_mcp_auth(db: Session, required_scope: str = "read") -> tuple[Optional[str], Optional[AuthContext]]:
    """Resolve MCP caller identity and optional DB-backed AuthContext.

    - If SMRITI_MCP_API_KEY is set, validates it strictly as a DB-backed `smk_...`
      credential (never falling back to SMRITI_MCP_USER_ID).
    - If unset, falls back to local single-user SMRITI_MCP_USER_ID mode, except for
      `read_shared` operations which ALWAYS fail closed without a scoped credential.
    """
    raw_token = os.getenv("SMRITI_MCP_API_KEY")
    if raw_token is None:
        raw_token = settings.mcp_api_key

    if raw_token is not None:
        token = raw_token.strip()
        if not token or not is_db_credential_token(token):
            raise ToolError("Invalid or unsupported SMRITI_MCP_API_KEY credential format.")
        try:
            ctx = authenticate_bearer_token(
                db=db,
                raw_token=token,
                required_scope=required_scope,
                audit_session_factory=SessionLocal,
                source_label="mcp_server",
            )
            return ctx.user_id, ctx
        except AuthorizationError as exc:
            raise ToolError(str(exc)) from exc
        except AuthenticationError as exc:
            raise ToolError(str(exc)) from exc

    if required_scope == "read_shared":
        raise ToolError(
            "Shared memory access requires a configured SMRITI_MCP_API_KEY credential with 'read_shared' scope."
        )

    return get_active_mcp_user_id(db), None


def execute_list_workspaces() -> Dict[str, Any]:
    """Execute list_workspaces scoped strictly to the authenticated/configured user."""
    try:
        with get_db_session() as db:
            active_user_id, auth_ctx = resolve_mcp_auth(db, required_scope="read")
            try:
                workspaces = memory_service.list_workspaces(
                    db=db,
                    user_id=active_user_id,
                    auth_context=auth_ctx,
                )
            except InsufficientScopeError as exc:
                _audit_mcp_authz_denied(auth_ctx, "insufficient_scope", "user", active_user_id or "unknown")
                raise ToolError(str(exc)) from exc
            if auth_ctx is not None:
                record_read_access_event(
                    auth_ctx,
                    operation="list_workspaces",
                    audit_to_db=_is_read_audit_enabled(),
                    session_factory=SessionLocal,
                )
            result = [
                {
                    "id": w.id,
                    "name": w.name,
                    "description": w.description or "",
                    "is_default": bool(w.is_default),
                }
                for w in workspaces
            ]
            return {"workspaces": result}
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("Error in list_workspaces")
        raise ToolError("Failed to list workspaces due to an internal error.") from exc


def execute_list_projects(workspace_id: StrictStr) -> Dict[str, Any]:
    """Execute list_projects business logic after validating workspace ownership."""
    w_id = validate_string_identifier(workspace_id, "workspace_id")
    try:
        with get_db_session() as db:
            active_user_id, auth_ctx = resolve_mcp_auth(db, required_scope="read")
            try:
                projects = memory_service.list_projects(
                    db=db,
                    workspace_id=w_id,
                    user_id=active_user_id,
                    auth_context=auth_ctx,
                )
            except InsufficientScopeError as exc:
                _audit_mcp_authz_denied(auth_ctx, "insufficient_scope", "workspace", w_id)
                raise ToolError(str(exc)) from exc
            except WorkspaceNotFoundError as exc:
                _audit_mcp_authz_denied(auth_ctx, "workspace_access_denied", "workspace", w_id)
                raise ToolError(f"Workspace not found: '{w_id}'") from exc
            if auth_ctx is not None:
                record_read_access_event(
                    auth_ctx,
                    operation="list_projects",
                    workspace_id=w_id,
                    audit_to_db=_is_read_audit_enabled(),
                    session_factory=SessionLocal,
                )
            result = [
                {
                    "id": p.id,
                    "workspace_id": p.workspace_id,
                    "name": p.name,
                    "description": p.description or "",
                    "goal": p.goal or "",
                    "status": p.status,
                }
                for p in projects
            ]
            return {"projects": result}
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("Error in list_projects")
        raise ToolError("Failed to list projects due to an internal error.") from exc


def execute_search_memories(
    query: StrictStr,
    workspace_id: StrictStr,
    project_id: Optional[StrictStr] = None,
    limit: StrictInt = 15,
    include_superseded: StrictBool = False,
    include_shared: StrictBool = False,
) -> Dict[str, Any]:
    """Execute search_memories business logic after validating workspace ownership."""
    q = validate_string_identifier(query, "query", max_length=2000)
    w_id = validate_string_identifier(workspace_id, "workspace_id")
    p_id = validate_optional_string(project_id, "project_id", max_length=255)
    checked_limit = validate_limit(limit)

    if not isinstance(include_superseded, bool):
        raise ToolError("Invalid input: 'include_superseded' must be a boolean.")
    if not isinstance(include_shared, bool):
        raise ToolError("Invalid input: 'include_shared' must be a boolean.")

    try:
        with get_db_session() as db:
            required_scope = "read_shared" if include_shared else "read"
            active_user_id, auth_ctx = resolve_mcp_auth(db, required_scope=required_scope)
            try:
                hits = memory_service.search_memories(
                    db=db,
                    user_id=active_user_id,
                    workspace_id=w_id,
                    query=q,
                    project_id=p_id,
                    limit=checked_limit,
                    include_superseded=bool(include_superseded),
                    auth_context=auth_ctx,
                    include_shared=bool(include_shared),
                )
            except InsufficientScopeError as exc:
                _audit_mcp_authz_denied(auth_ctx, "insufficient_scope", "workspace", w_id)
                raise ToolError(str(exc)) from exc
            except WorkspaceNotFoundError as exc:
                _audit_mcp_authz_denied(auth_ctx, "workspace_access_denied", "workspace", w_id)
                raise ToolError(f"Workspace not found: '{w_id}'") from exc
            except ProjectNotFoundError as exc:
                _audit_mcp_authz_denied(auth_ctx, "project_access_denied", "project", p_id or w_id)
                raise ToolError(str(exc)) from exc
            except InvalidQueryError as exc:
                raise ToolError(f"Invalid input: {exc}") from exc

            if auth_ctx is not None:
                record_read_access_event(
                    auth_ctx,
                    operation="search_memories",
                    workspace_id=w_id,
                    project_id=p_id,
                    audit_to_db=_is_read_audit_enabled(),
                    session_factory=SessionLocal,
                )

            items = [
                {
                    "id": hit.id,
                    "type": hit.type,
                    "title": hit.title,
                    "content": hit.content,
                    "score": round(float(hit.score), 4),
                    "metadata": hit.metadata,
                    "freshness": hit.freshness.model_dump(mode="json") if hit.freshness else None,
                }
                for hit in hits
            ]
            return {"results": items}
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("Error in search_memories")
        raise ToolError("Failed to search memories due to an internal error.") from exc


def execute_build_context_package(
    workspace_id: StrictStr,
    project_id: StrictStr,
    query: Optional[StrictStr] = None,
    task_description: Optional[StrictStr] = None,
    include_shared: StrictBool = False,
) -> Dict[str, Any]:
    """Execute build_context_package business logic after validating workspace ownership."""
    w_id = validate_string_identifier(workspace_id, "workspace_id")
    p_id = validate_string_identifier(project_id, "project_id")
    q_cleaned = validate_optional_string(query, "query", max_length=2000) or ""
    t_desc_cleaned = validate_optional_string(task_description, "task_description", max_length=4000)

    if not isinstance(include_shared, bool):
        raise ToolError("Invalid input: 'include_shared' must be a boolean.")

    # Combine query and task_description if both are provided for memory retrieval and prompt synthesis
    effective_query = q_cleaned
    if t_desc_cleaned:
        if effective_query:
            effective_query = f"{effective_query} - {t_desc_cleaned}"
        else:
            effective_query = t_desc_cleaned

    try:
        with get_db_session() as db:
            required_scope = "read_shared" if include_shared else "read"
            active_user_id, auth_ctx = resolve_mcp_auth(db, required_scope=required_scope)
            try:
                package = memory_service.build_context_package(
                    db=db,
                    user_id=active_user_id,
                    workspace_id=w_id,
                    query=effective_query,
                    project_id=p_id,
                    auth_context=auth_ctx,
                    include_shared=bool(include_shared),
                )
            except InsufficientScopeError as exc:
                _audit_mcp_authz_denied(auth_ctx, "insufficient_scope", "workspace", w_id)
                raise ToolError(str(exc)) from exc
            except WorkspaceNotFoundError as exc:
                _audit_mcp_authz_denied(auth_ctx, "workspace_access_denied", "workspace", w_id)
                raise ToolError(f"Workspace not found: '{w_id}'") from exc
            except ProjectNotFoundError as exc:
                _audit_mcp_authz_denied(auth_ctx, "project_access_denied", "project", p_id)
                raise ToolError(str(exc)) from exc

            if auth_ctx is not None:
                record_read_access_event(
                    auth_ctx,
                    operation="build_context_package",
                    workspace_id=w_id,
                    project_id=p_id,
                    audit_to_db=_is_read_audit_enabled(),
                    session_factory=SessionLocal,
                )

            return package.model_dump()
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("Error in build_context_package")
        raise ToolError("Failed to build context package due to an internal error.") from exc


def execute_get_memory_versions(
    memory_id: StrictStr,
    workspace_id: StrictStr,
) -> Dict[str, Any]:
    """Execute read-only memory version history lookup scoped strictly to workspace_id."""
    m_id = validate_string_identifier(memory_id, "memory_id")
    w_id = validate_string_identifier(workspace_id, "workspace_id")
    try:
        with get_db_session() as db:
            active_user_id, auth_ctx = resolve_mcp_auth(db, required_scope="read")
            try:
                versions = memory_service.get_memory_versions(
                    db=db,
                    memory_id=m_id,
                    workspace_id=w_id,
                    auth_context=auth_ctx,
                    user_id=active_user_id,
                )
            except InsufficientScopeError as exc:
                _audit_mcp_authz_denied(auth_ctx, "insufficient_scope", "memory", m_id)
                raise ToolError(str(exc)) from exc
            except MemoryNotFoundError as exc:
                _audit_mcp_authz_denied(auth_ctx, "memory_access_denied", "memory", m_id)
                raise ToolError(str(exc)) from exc

            if auth_ctx is not None:
                record_read_access_event(
                    auth_ctx,
                    operation="get_memory_versions",
                    workspace_id=w_id,
                    audit_to_db=_is_read_audit_enabled(),
                    session_factory=SessionLocal,
                )

            return {
                "memory_id": m_id,
                "versions": [
                    {
                        "id": v.id,
                        "memory_id": v.memory_id,
                        "version_number": v.version_number,
                        "statement": v.statement,
                        "rationale": v.rationale,
                        "status": v.status,
                        "change_reason": v.change_reason,
                        "created_at": v.created_at.isoformat() if v.created_at else None,
                    }
                    for v in versions
                ],
            }
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("Error in get_memory_versions")
        raise ToolError("Failed to fetch memory versions due to an internal error.") from exc


def execute_get_shared_memory(
    memory_id: StrictStr,
    workspace_id: StrictStr,
) -> Dict[str, Any]:
    """Fetch a single explicitly shared memory (strictly requires `read_shared` credential)."""
    m_id = validate_string_identifier(memory_id, "memory_id")
    w_id = validate_string_identifier(workspace_id, "workspace_id")
    try:
        with get_db_session() as db:
            active_user_id, auth_ctx = resolve_mcp_auth(db, required_scope="read_shared")
            try:
                payload = memory_service.get_shared_memory(
                    db=db,
                    memory_id=m_id,
                    workspace_id=w_id,
                    auth_context=auth_ctx,
                    user_id=active_user_id,
                )
            except InsufficientScopeError as exc:
                _audit_mcp_authz_denied(auth_ctx, "insufficient_scope", "memory", m_id)
                raise ToolError(str(exc)) from exc
            except MemoryNotFoundError as exc:
                _audit_mcp_authz_denied(auth_ctx, "shared_memory_access_denied", "memory", m_id)
                raise ToolError(str(exc)) from exc

            if auth_ctx is not None:
                record_read_access_event(
                    auth_ctx,
                    operation="get_shared_memory",
                    workspace_id=w_id,
                    audit_to_db=_is_read_audit_enabled(),
                    session_factory=SessionLocal,
                )
            return payload
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("Error in get_shared_memory")
        raise ToolError("Failed to fetch shared memory due to an internal error.") from exc


def execute_get_shared_subgraph(
    share_id: StrictStr,
    workspace_id: StrictStr,
) -> Dict[str, Any]:
    """Fetch an explicitly shared subgraph (strictly requires `read_shared` credential)."""
    s_id = validate_string_identifier(share_id, "share_id")
    w_id = validate_string_identifier(workspace_id, "workspace_id")
    try:
        with get_db_session() as db:
            active_user_id, auth_ctx = resolve_mcp_auth(db, required_scope="read_shared")
            try:
                payload = memory_service.get_shared_subgraph(
                    db=db,
                    share_id=s_id,
                    workspace_id=w_id,
                    auth_context=auth_ctx,
                    user_id=active_user_id,
                )
            except InsufficientScopeError as exc:
                _audit_mcp_authz_denied(auth_ctx, "insufficient_scope", "workspace_share", s_id)
                raise ToolError(str(exc)) from exc
            except ShareNotFoundError as exc:
                _audit_mcp_authz_denied(auth_ctx, "shared_subgraph_access_denied", "workspace_share", s_id)
                raise ToolError(str(exc)) from exc

            if auth_ctx is not None:
                record_read_access_event(
                    auth_ctx,
                    operation="get_shared_subgraph",
                    workspace_id=w_id,
                    audit_to_db=_is_read_audit_enabled(),
                    session_factory=SessionLocal,
                )
            return payload
    except ToolError:
        raise
    except Exception as exc:
        logger.exception("Error in get_shared_subgraph")
        raise ToolError("Failed to fetch shared subgraph due to an internal error.") from exc


def create_mcp_server() -> MCPServer:
    """Factory creating and configuring the SMRITI MCP server with 7 read-only tools."""
    server = MCPServer(
        name="smriti",
        version="0.1.0",
        instructions=(
            "SMRITI Model Context Protocol server. Provides read-only access to "
            "workspaces, projects, hybrid memory search (with temporal freshness), "
            "synthesized context packages, memory version history, and explicitly "
            "authorized shared memories/subgraphs."
        ),
    )

    @server.tool(
        name="list_workspaces",
        description="List all available SMRITI workspaces with their IDs, names, and descriptions.",
    )
    def list_workspaces() -> Dict[str, Any]:
        """List available workspaces without exposing user credentials or private auth metadata."""
        return execute_list_workspaces()

    @server.tool(
        name="list_projects",
        description="List projects belonging to a specified workspace.",
    )
    def list_projects(workspace_id: StrictStr) -> Dict[str, Any]:
        """List projects belonging to workspace_id.

        Validates workspace existence and isolates results to the given workspace.
        """
        return execute_list_projects(workspace_id)

    @server.tool(
        name="search_memories",
        description=(
            "Search SMRITI memories using calibrated hybrid retrieval (lexical, vector, knowledge graph, and temporal freshness). "
            "Requires query and workspace_id. Optional project_id, limit (1-20), include_superseded, and include_shared "
            "(include_shared requires SMRITI_MCP_API_KEY with 'read_shared' scope)."
        ),
    )
    def search_memories(
        query: StrictStr,
        workspace_id: StrictStr,
        project_id: Optional[StrictStr] = None,
        limit: StrictInt = 15,
        include_superseded: StrictBool = False,
        include_shared: StrictBool = False,
    ) -> Dict[str, Any]:
        """Perform hybrid memory search scoped strictly to the given workspace.

        Validates workspace existence and ensures any supplied project belongs to that workspace.
        """
        return execute_search_memories(
            query=query,
            workspace_id=workspace_id,
            project_id=project_id,
            limit=limit,
            include_superseded=include_superseded,
            include_shared=include_shared,
        )

    @server.tool(
        name="build_context_package",
        description=(
            "Synthesize a portable context package containing relevant memories, temporal freshness, active tasks, "
            "architecture choices, constraints, and a formatted prompt for target AI models. "
            "Requires workspace_id and project_id. Optional query, task_description, and include_shared "
            "(include_shared requires SMRITI_MCP_API_KEY with 'read_shared' scope)."
        ),
    )
    def build_context_package(
        workspace_id: StrictStr,
        project_id: StrictStr,
        query: Optional[StrictStr] = None,
        task_description: Optional[StrictStr] = None,
        include_shared: StrictBool = False,
    ) -> Dict[str, Any]:
        """Synthesize a portable context package scoped strictly to a workspace.

        Validates workspace existence and ensures the supplied project belongs to that workspace.
        """
        return execute_build_context_package(
            workspace_id=workspace_id,
            project_id=project_id,
            query=query,
            task_description=task_description,
            include_shared=include_shared,
        )

    @server.tool(
        name="get_memory_versions",
        description=(
            "Retrieve chronological historical versions of a memory within an owned workspace (read-only). "
            "Requires memory_id and workspace_id."
        ),
    )
    def get_memory_versions(
        memory_id: StrictStr,
        workspace_id: StrictStr,
    ) -> Dict[str, Any]:
        """Return historical MemoryVersion entries for memory_id in workspace_id."""
        return execute_get_memory_versions(memory_id=memory_id, workspace_id=workspace_id)

    @server.tool(
        name="get_shared_memory",
        description=(
            "Fetch a single explicitly shared memory targeting an owned workspace (read-only). "
            "Requires SMRITI_MCP_API_KEY configured with 'read_shared' scope."
        ),
    )
    def get_shared_memory(
        memory_id: StrictStr,
        workspace_id: StrictStr,
    ) -> Dict[str, Any]:
        """Return an explicitly shared memory if active and authorized by 'read_shared'."""
        return execute_get_shared_memory(memory_id=memory_id, workspace_id=workspace_id)

    @server.tool(
        name="get_shared_subgraph",
        description=(
            "Fetch an explicitly shared subgraph of allowlisted memories and edges targeting an owned workspace (read-only). "
            "Requires SMRITI_MCP_API_KEY configured with 'read_shared' scope."
        ),
    )
    def get_shared_subgraph(
        share_id: StrictStr,
        workspace_id: StrictStr,
    ) -> Dict[str, Any]:
        """Return an explicitly shared subgraph if active and authorized by 'read_shared'."""
        return execute_get_shared_subgraph(share_id=share_id, workspace_id=workspace_id)

    return server


# Global module-level server instance
mcp_server = create_mcp_server()


def main() -> None:
    """Run the SMRITI MCP server using stdio transport or execute administrative initialization."""
    parser = argparse.ArgumentParser(description="SMRITI Model Context Protocol (MCP) server")
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Explicitly initialize database tables and seed default entities",
    )
    parser.add_argument(
        "--rebuild-indices",
        action="store_true",
        help="Explicitly rebuild vector store and graph indices from the database",
    )
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Execute administrative initialization and index rebuild, then exit without starting stdio server",
    )
    args, _ = parser.parse_known_args()

    allow_write = args.init_db or args.init_only
    rebuild = args.rebuild_indices or args.init_only

    bootstrap_server(allow_write_init=allow_write, rebuild_indices=rebuild)

    if args.init_only:
        logger.info("Administrative initialization completed. Exiting.")
        return

    logger.info("Starting SMRITI MCP server on stdio transport...")
    mcp_server.run(transport="stdio")



if __name__ == "__main__":
    main()
