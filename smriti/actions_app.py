"""SMRITI Phase 4.2 — Dedicated Read-Only ChatGPT Custom GPT Actions Application.

Provides a dedicated, strictly read-only ASGI application with an isolated OpenAPI
schema for ChatGPT Custom GPT Actions.
"""

from contextlib import asynccontextmanager, nullcontext
import json
import logging
import math
import os
import secrets
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Security, status
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import inspect as sa_inspect, text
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
    REQUIRED_SCHEMA_TABLES,
    DatabaseNotInitializedError,
    InsufficientScopeError,
    InvalidQueryError,
    ProjectNotFoundError,
    WorkspaceNotFoundError,
    memory_service,
)
from smriti.models import (
    Project,
    SessionLocal,
    User,
    Workspace,
    engine,
    get_db,
)
from smriti.schemas import (
    PortableContextPackage,
    ProjectRead,
    SearchResultItem,
    WorkspaceRead,
)
from smriti.vector_store import (
    InMemoryVectorStore,
    get_vector_store,
    vector_store,
)

logger = logging.getLogger("smriti.actions_app")

# Process-local lock protecting ONLY the JSON-backed InMemoryVectorStore cache reload
# and read consistency window. Not acquired for PostgreSQL/PgVectorStore requests,
# because graph traversal and vector retrieval are both database-native.
_actions_lock = threading.Lock()

# Vector cache signature tracking: (st_mtime_ns, st_size)
_last_vector_signature: Optional[Tuple[int, int]] = None

# HTTP Bearer scheme for OpenAPI and credential extraction.
# auto_error=False allows uniform, explicit 401 handling with WWW-Authenticate: Bearer.
bearer_scheme = HTTPBearer(scheme_name="BearerAuth", auto_error=False)

WORKSPACE_ID_DESCRIPTION = "Target workspace ID (must be owned by the user)"
READINESS_REQUIRED_TABLES = (*REQUIRED_SCHEMA_TABLES, "api_credentials")


def check_database_initialized(db: Session) -> None:
    """Verify that required database schema tables exist without executing DDL."""
    try:
        memory_service.check_database_initialized(db)
    except DatabaseNotInitializedError as exc:
        raise RuntimeError(
            f"{exc} Initialize the database using standard migrations or smriti.mcp_server --init-db before starting Actions."
        ) from exc


def _is_read_audit_enabled() -> bool:
    raw = os.getenv("SMRITI_AUDIT_READ_ACCESS")
    if raw is not None:
        return raw.strip().lower() == "true"
    return bool(settings.audit_read_access)


def validate_startup_configuration() -> str:
    """Validate Actions startup configuration without creating tables or seeding records.

    - If either SMRITI_ACTIONS_API_KEY or SMRITI_ACTIONS_USER_ID is provided, validates
      both are non-blank, the database is initialized, and the bound user exists.
    - If neither legacy env var is set, requires the database to be initialized with the
      `api_credentials` table for multi-user DB-backed credential authentication.
    """
    raw_api_key = os.getenv("SMRITI_ACTIONS_API_KEY")
    if raw_api_key is None:
        raw_api_key = settings.actions_api_key
    raw_user_id = os.getenv("SMRITI_ACTIONS_USER_ID")
    if raw_user_id is None:
        raw_user_id = settings.actions_user_id

    legacy_requested = bool(raw_api_key is not None or raw_user_id is not None)

    db: Session = SessionLocal()
    try:
        check_database_initialized(db)

        if legacy_requested:
            if not raw_api_key or not raw_api_key.strip():
                raise RuntimeError(
                    "SMRITI_ACTIONS_API_KEY is not configured or is empty. "
                    "You must configure a secret bearer token to start the ChatGPT Actions application."
                )
            if not raw_user_id or not raw_user_id.strip():
                raise RuntimeError(
                    "SMRITI_ACTIONS_USER_ID is not configured or is empty. "
                    "You must explicitly specify the bound user ID for the ChatGPT Actions application."
                )
            clean_user_id = raw_user_id.strip()
            user = db.query(User).filter(User.id == clean_user_id).first()
            if not user:
                raise RuntimeError(
                    f"Configured SMRITI_ACTIONS_USER_ID '{clean_user_id}' does not exist in the database. "
                    "Ensure the user exists before launching the Actions application."
                )
            return clean_user_id

        # DB-backed multi-user mode requires api_credentials table
        target_engine = db.get_bind() if hasattr(db, "get_bind") else engine
        if not sa_inspect(target_engine).has_table("api_credentials"):
            raise RuntimeError(
                "No legacy Actions env credentials are configured and the 'api_credentials' table is missing. "
                "Run Alembic migrations or configure SMRITI_ACTIONS_API_KEY and SMRITI_ACTIONS_USER_ID."
            )
        return "db-backed-multi-user"
    finally:
        db.close()


def get_configured_api_key() -> str:
    """Retrieve the configured legacy API key or raise HTTP 503."""
    api_key = os.getenv("SMRITI_ACTIONS_API_KEY") or settings.actions_api_key
    if not api_key or not api_key.strip():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChatGPT Actions API is not configured on this server.",
        )
    return api_key.strip()


def get_configured_user_id() -> str:
    """Retrieve the configured legacy user ID or raise HTTP 503."""
    user_id = os.getenv("SMRITI_ACTIONS_USER_ID") or settings.actions_user_id
    if not user_id or not user_id.strip():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ChatGPT Actions User ID is not configured on this server.",
        )
    return user_id.strip()


def _audit_authz_denied(auth_ctx: AuthContext, reason: str, resource_type: str, resource_id: str) -> None:
    record_independent_audit_event(
        action="authz_denied",
        entity_type=resource_type,
        entity_id=resource_id,
        details={
            "reason": reason,
            "key_prefix": auth_ctx.key_prefix,
            "legacy_env": auth_ctx.is_legacy_env,
            "source": "actions_api",
        },
        actor_user_id=auth_ctx.user_id,
        credential_id=auth_ctx.credential_id,
        session_factory=SessionLocal,
        rate_limit_subject=f"{auth_ctx.credential_id or auth_ctx.user_id}:{resource_id}",
    )


def verify_actions_auth(
    credentials: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
    db: Session = Depends(get_db),
) -> AuthContext:
    """Verify bearer authentication and return a read-scoped AuthContext.

    1. Tokens with the `smk_` prefix are ALWAYS validated exclusively against
       the `api_credentials` database table and NEVER fall back to legacy env auth.
    2. Non-`smk_` tokens fall back to explicitly configured legacy env credentials
       (read-only, requiring both SMRITI_ACTIONS_API_KEY and SMRITI_ACTIONS_USER_ID).
    """
    if credentials is None or not credentials.credentials:
        record_independent_audit_event(
            action="auth_failed",
            entity_type="api_credential",
            entity_id="missing",
            details={"reason": "missing_credentials", "source": "actions_api"},
            session_factory=SessionLocal,
            rate_limit_subject="actions_api:missing",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    provided_key = credentials.credentials.strip()

    # Primary path: DB-backed provider-neutral credentials (strictly no legacy fallback)
    if is_db_credential_token(provided_key):
        try:
            return authenticate_bearer_token(
                db=db,
                raw_token=provided_key,
                required_scope="read",
                audit_session_factory=SessionLocal,
                source_label="actions_api",
            )
        except AuthorizationError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=str(exc),
            ) from exc
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    # Transitional legacy fallback: requires BOTH env vars explicitly configured (read-only)
    expected_key = get_configured_api_key()
    if not secrets.compare_digest(provided_key, expected_key):
        record_independent_audit_event(
            action="auth_failed",
            entity_type="api_credential",
            entity_id="legacy_env",
            details={"reason": "invalid_legacy_token", "source": "actions_api"},
            session_factory=SessionLocal,
            rate_limit_subject="actions_api:legacy",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    target_user_id = get_configured_user_id()
    user = db.query(User).filter(User.id == target_user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Configured Actions user could not be found.",
        )
    return AuthContext(
        user_id=user.id,
        credential_id=None,
        key_prefix=None,
        label="legacy-env",
        scopes=frozenset({"read"}),
        allowed_workspace_ids=None,
        allowed_project_ids=None,
        is_legacy_env=True,
    )


def _validate_vector_entry(
    doc_id: str,
    item: Any,
    expected_dim: Optional[int],
) -> None:
    """Validate structure, dimension, numeric finiteness, and metadata of a cache entry."""
    if not isinstance(item, dict):
        raise ValueError(f"Entry '{doc_id}' in vector cache must be an object.")
    if "vector" not in item:
        raise ValueError(f"Entry '{doc_id}' missing required 'vector' field.")

    vec_raw = item["vector"]
    if not isinstance(vec_raw, (list, tuple)):
        raise ValueError(f"Entry '{doc_id}' vector must be a list of floats.")
    if expected_dim is not None and len(vec_raw) != expected_dim:
        raise ValueError(
            f"Entry '{doc_id}' vector dimension mismatch: expected {expected_dim}, got {len(vec_raw)}."
        )

    for elem in vec_raw:
        if isinstance(elem, bool) or not isinstance(elem, (int, float)) or not math.isfinite(elem):
            raise ValueError(f"Entry '{doc_id}' vector contains non-finite or non-numeric element: {elem!r}")

    if "metadata" in item and not isinstance(item["metadata"], dict):
        raise ValueError(f"Entry '{doc_id}' metadata must be a dictionary.")


def _validate_vector_cache_payload(storage_path: str, expected_dim: Optional[int]) -> None:
    """Read and validate the vector cache JSON file before loading."""
    try:
        with open(storage_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Vector cache payload must be a JSON object mapping doc IDs.")

        for doc_id, item in data.items():
            _validate_vector_entry(doc_id, item, expected_dim)
    except Exception as parse_err:
        logger.exception("Corrupted, malformed, or dimension-incompatible vector store cache file detected")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory search cache is currently unavailable.",
        ) from parse_err


def _reload_vector_cache_if_changed(active_vs: Any) -> None:
    """Check storage/vectors.json signature and reload cache read-only if changed."""
    global _last_vector_signature

    storage_path = getattr(vector_store, "storage_path", None)
    load_fn = getattr(vector_store, "load", None)

    if not (
        isinstance(active_vs, InMemoryVectorStore)
        and callable(load_fn)
        and storage_path
        and os.path.exists(storage_path)
    ):
        return

    try:
        stat_res = os.stat(storage_path)
        sig = (stat_res.st_mtime_ns, stat_res.st_size)
        if _last_vector_signature is not None and sig == _last_vector_signature:
            return

        expected_dim = getattr(active_vs.embedding_provider, "dimension", None)
        _validate_vector_cache_payload(storage_path, expected_dim)
        load_fn()
        _last_vector_signature = sig
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error refreshing vector store cache from disk")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory search cache is currently unavailable.",
        ) from exc


def _request_cache_lock():
    """Return the process-local lock only when using the JSON-backed InMemoryVectorStore."""
    active_vs = get_vector_store()
    if isinstance(active_vs, InMemoryVectorStore) and callable(getattr(vector_store, "load", None)):
        return _actions_lock
    return nullcontext()


def refresh_caches_if_needed(db: Session) -> None:
    """Synchronize process-local JSON vector cache read-only when active.

    Graph retrieval is now DB-native and workspace-scoped, so no global NetworkX
    graph rebuild occurs during Actions requests.
    """
    active_vs = get_vector_store()
    _reload_vector_cache_if_changed(active_vs)


def get_verified_workspace(db: Session, workspace_id: str, user_id: str) -> Workspace:
    """Look up a workspace by id and verify ownership by the bound Actions user."""
    try:
        return memory_service.verify_workspace(db, workspace_id, user_id)
    except WorkspaceNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


def get_verified_project(db: Session, project_id: str, workspace_id: str) -> Project:
    """Look up a project by id and verify it belongs to workspace_id."""
    try:
        return memory_service.verify_project(db, project_id, workspace_id)
    except ProjectNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@asynccontextmanager
async def actions_lifespan(app_instance: FastAPI):
    """Validate environment configuration and database readiness on startup."""
    validate_startup_configuration()
    # Initial read-only vector load only for non-PostgreSQL JSON-backed InMemoryVectorStore.
    # On PostgreSQL, vector retrieval is database-native and model initialization is lazy.
    if engine.name != "postgresql":
        load_fn = getattr(vector_store, "load", None)
        if isinstance(get_vector_store(), InMemoryVectorStore) and callable(load_fn):
            load_fn()
    yield


app = FastAPI(
    title="Project SMRITI ChatGPT Actions API",
    description="Dedicated read-only API surface for ChatGPT Custom GPT Actions to retrieve SMRITI workspaces, projects, memories, and context packages.",
    version="0.1.0",
    docs_url=None,       # Disable interactive Swagger UI
    redoc_url=None,      # Disable ReDoc UI
    openapi_url=None,    # Disabled unauthenticated default route
    lifespan=actions_lifespan,
)


def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    # Filter routes to exclude the openapi.json route itself from the exported schema
    schema_routes = [
        route for route in app.routes
        if getattr(route, "path", None) != "/actions/openapi.json"
    ]
    openapi_schema = get_openapi(
        title="Project SMRITI ChatGPT Actions API",
        version="0.1.0",
        description="Dedicated read-only API surface for ChatGPT Custom GPT Actions.",
        routes=schema_routes,
    )
    # Add Bearer authentication security scheme to OpenAPI
    openapi_schema["components"] = openapi_schema.get("components", {})
    openapi_schema["components"]["securitySchemes"] = {
        "BearerAuth": {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "APIKey",
            "description": "Provide your SMRITI Actions API Key as a Bearer token.",
        }
    }
    openapi_schema["security"] = [{"BearerAuth": []}]
    # Ensure every operation's security requirement explicitly references BearerAuth
    for path_item in openapi_schema.get("paths", {}).values():
        for op in path_item.values():
            op["security"] = [{"BearerAuth": []}]
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


# --- Unauthenticated Operational Health Probes (excluded from OpenAPI) ---
@app.get("/health/live", include_in_schema=False)
def health_live():
    """Liveness probe confirming the Actions process is responsive without touching the database."""
    return {"status": "alive"}


@app.get("/health/ready", include_in_schema=False)
def health_ready(db: Session = Depends(get_db)):
    """Readiness probe verifying database connectivity and required Task 2.5 schema tables."""
    try:
        db.execute(text("SELECT 1"))
        target_engine = db.get_bind() if hasattr(db, "get_bind") else engine
        insp = sa_inspect(target_engine)
        missing_tables = [t for t in READINESS_REQUIRED_TABLES if not insp.has_table(t)]
        if missing_tables:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"status": "not_ready", "reason": "schema_not_initialized"},
            )
    except Exception:
        logger.warning("Readiness probe failed: database connectivity or inspection error")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "reason": "database_unavailable"},
        )
    return {"status": "ready"}


# --- Authenticated OpenAPI Schema Endpoint ---
@app.get("/actions/openapi.json", include_in_schema=False)
def get_actions_openapi_schema(auth_ctx: AuthContext = Depends(verify_actions_auth)):
    """Return the dedicated OpenAPI schema for ChatGPT Actions, protected by bearer authentication."""
    record_read_access_event(
        auth_ctx,
        operation="openapi_schema",
        audit_to_db=_is_read_audit_enabled(),
        session_factory=SessionLocal,
    )
    return custom_openapi()


# --- 1. GET /actions/workspaces ---
@app.get("/actions/workspaces", response_model=List[WorkspaceRead])
def list_workspaces(
    auth_ctx: AuthContext = Depends(verify_actions_auth),
    db: Session = Depends(get_db),
):
    """List workspaces owned by the authenticated user (within credential scope)."""
    try:
        workspaces = memory_service.list_workspaces(db=db, auth_context=auth_ctx)
    except InsufficientScopeError as exc:
        _audit_authz_denied(auth_ctx, "insufficient_scope", "user", auth_ctx.user_id)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    record_read_access_event(
        auth_ctx,
        operation="list_workspaces",
        audit_to_db=_is_read_audit_enabled(),
        session_factory=SessionLocal,
    )
    return workspaces


# --- 2. GET /actions/projects ---
@app.get("/actions/projects", response_model=List[ProjectRead])
def list_projects(
    workspace_id: str = Query(..., description=WORKSPACE_ID_DESCRIPTION),
    auth_ctx: AuthContext = Depends(verify_actions_auth),
    db: Session = Depends(get_db),
):
    """List projects in an owned workspace (within credential scope)."""
    try:
        projects = memory_service.list_projects(
            db=db,
            workspace_id=workspace_id,
            auth_context=auth_ctx,
        )
    except InsufficientScopeError as exc:
        _audit_authz_denied(auth_ctx, "insufficient_scope", "workspace", workspace_id)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except WorkspaceNotFoundError as exc:
        _audit_authz_denied(auth_ctx, "workspace_access_denied", "workspace", workspace_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    record_read_access_event(
        auth_ctx,
        operation="list_projects",
        workspace_id=workspace_id,
        audit_to_db=_is_read_audit_enabled(),
        session_factory=SessionLocal,
    )
    return projects


# --- 3. GET /actions/search ---
@app.get("/actions/search", response_model=List[SearchResultItem])
def search_memories(
    query: str = Query(..., min_length=1, description="Search query string"),
    workspace_id: str = Query(..., min_length=1, description=WORKSPACE_ID_DESCRIPTION),
    project_id: Optional[str] = Query(None, description="Optional project ID to scope search within workspace"),
    limit: int = Query(15, ge=1, le=20, description="Maximum results to return (1-20)"),
    include_shared: bool = Query(
        False,
        description="Include explicitly shared memories targeting this workspace (requires credential scope 'read_shared')",
    ),
    auth_ctx: AuthContext = Depends(verify_actions_auth),
    db: Session = Depends(get_db),
):
    """Search memories within an owned workspace using calibrated hybrid retrieval."""
    with _request_cache_lock():
        refresh_caches_if_needed(db)
        try:
            results = memory_service.search_memories(
                db=db,
                user_id=None,
                workspace_id=workspace_id,
                query=query,
                project_id=project_id,
                limit=limit,
                include_superseded=False,
                auth_context=auth_ctx,
                include_shared=include_shared,
            )
        except InsufficientScopeError as exc:
            _audit_authz_denied(auth_ctx, "insufficient_scope", "workspace", workspace_id)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except WorkspaceNotFoundError as exc:
            _audit_authz_denied(auth_ctx, "workspace_access_denied", "workspace", workspace_id)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ProjectNotFoundError as exc:
            _audit_authz_denied(auth_ctx, "project_access_denied", "project", project_id or workspace_id)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except InvalidQueryError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Error during memory retrieval or graph expansion")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Memory context graph is currently unavailable.",
            ) from exc
    record_read_access_event(
        auth_ctx,
        operation="search_memories",
        workspace_id=workspace_id,
        project_id=project_id,
        audit_to_db=_is_read_audit_enabled(),
        session_factory=SessionLocal,
    )
    return results


# --- 4. GET /actions/context ---
@app.get("/actions/context", response_model=PortableContextPackage)
def get_context_package(
    query: str = Query(..., min_length=1, description="Query string for relevant context retrieval"),
    workspace_id: str = Query(..., min_length=1, description=WORKSPACE_ID_DESCRIPTION),
    project_id: Optional[str] = Query(None, description="Optional project ID to scope context package"),
    include_shared: bool = Query(
        False,
        description="Include explicitly shared memories targeting this workspace (requires credential scope 'read_shared')",
    ),
    auth_ctx: AuthContext = Depends(verify_actions_auth),
    db: Session = Depends(get_db),
):
    """Synthesize a portable context package for a query scoped to an owned workspace."""
    with _request_cache_lock():
        refresh_caches_if_needed(db)
        try:
            package = memory_service.build_context_package(
                db=db,
                user_id=None,
                workspace_id=workspace_id,
                query=query,
                project_id=project_id,
                auth_context=auth_ctx,
                include_shared=include_shared,
            )
        except InsufficientScopeError as exc:
            _audit_authz_denied(auth_ctx, "insufficient_scope", "workspace", workspace_id)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except WorkspaceNotFoundError as exc:
            _audit_authz_denied(auth_ctx, "workspace_access_denied", "workspace", workspace_id)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except ProjectNotFoundError as exc:
            _audit_authz_denied(auth_ctx, "project_access_denied", "project", project_id or workspace_id)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Error during context synthesis or graph expansion")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Memory context graph is currently unavailable.",
            ) from exc
    record_read_access_event(
        auth_ctx,
        operation="build_context_package",
        workspace_id=workspace_id,
        project_id=project_id,
        audit_to_db=_is_read_audit_enabled(),
        session_factory=SessionLocal,
    )
    return package
