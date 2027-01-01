"""SMRITI Stage 2 — Provider-Neutral Multi-User Authentication & Audit.

Implements:
- Cryptographically secure API credentials in format `smk_<12-hex-key-id>.<secret>`.
- SHA-256 secret digest storage (independent of SMRITI_SECRET_KEY rotation) and
  constant-time verification via `secrets.compare_digest()`.
- Revocation, expiration, ownership enforcement, permission scopes, and optional
  workspace/project allowlists.
- Audit logging into the existing `audit_logs` table with anti-flooding rate limiting
  for failure events and dedicated short-lived sessions so failed auth never aborts
  unrelated caller transactions.
- Structured application logging for successful reads (keeping GET requests strictly
  database-read-only unless SMRITI_AUDIT_READ_ACCESS=true).
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import logging
import re
import secrets
import threading
import time
from typing import Any, Callable, Deque, Dict, FrozenSet, Iterable, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from smriti.models import ApiCredential, AuditLog, Project, SessionLocal, User, Workspace

logger = logging.getLogger("smriti.auth")

TOKEN_PREFIX_MARKER = "smk_"
TOKEN_REGEX = re.compile(r"^smk_([0-9a-f]{12})\.([A-Za-z0-9_-]{43,})$")
SUPPORTED_SCOPES: FrozenSet[str] = frozenset({"read", "write", "read_shared"})

# Failure audit rate-limiting defaults
DEFAULT_FAILURE_AUDIT_WINDOW_SECONDS = 60.0
DEFAULT_FAILURE_AUDIT_MAX_EVENTS = 10
MAX_RATE_LIMIT_BUCKETS = 4096


class AuthError(Exception):
    """Base authentication/authorization error."""


class AuthenticationError(AuthError):
    """Raised when credentials are missing, malformed, unknown, revoked, or expired."""


class AuthorizationError(AuthError):
    """Raised when authenticated credentials lack required scope or resource access."""


class CredentialValidationError(AuthError):
    """Raised when credential creation parameters are invalid or unsafe."""


class CredentialNotFoundError(AuthError):
    """Raised uniformly when a credential does not exist or is not owned by the actor."""


@dataclass(frozen=True)
class AuthContext:
    """Verified identity and authorization constraints resolved from a credential."""

    user_id: str
    credential_id: Optional[str]
    key_prefix: Optional[str]
    label: str
    scopes: FrozenSet[str]
    allowed_workspace_ids: Optional[FrozenSet[str]] = None
    allowed_project_ids: Optional[FrozenSet[str]] = None
    is_legacy_env: bool = False

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes

    def allows_workspace(self, workspace_id: str) -> bool:
        if self.allowed_workspace_ids is None:
            return True
        return workspace_id in self.allowed_workspace_ids

    def allows_project(self, project_id: str) -> bool:
        if self.allowed_project_ids is None:
            return True
        return project_id in self.allowed_project_ids


class _FailureAuditRateLimiter:
    """Thread-safe sliding-window rate limiter preventing failure audit log floods."""

    def __init__(
        self,
        window_seconds: float = DEFAULT_FAILURE_AUDIT_WINDOW_SECONDS,
        max_events: int = DEFAULT_FAILURE_AUDIT_MAX_EVENTS,
        max_buckets: int = MAX_RATE_LIMIT_BUCKETS,
    ) -> None:
        self._window_seconds = window_seconds
        self._max_events = max_events
        self._max_buckets = max_buckets
        self._lock = threading.Lock()
        self._buckets: Dict[Tuple[str, str, str], Deque[float]] = {}

    def allow(self, action: str, reason: str, subject: str) -> bool:
        now = time.monotonic()
        cutoff = now - self._window_seconds
        key = (action, reason, subject[:64])

        with self._lock:
            if len(self._buckets) >= self._max_buckets and key not in self._buckets:
                stale_keys = [
                    k for k, dq in self._buckets.items()
                    if not dq or dq[-1] <= cutoff
                ]
                for stale in stale_keys:
                    self._buckets.pop(stale, None)
                if len(self._buckets) >= self._max_buckets:
                    oldest_key = min(self._buckets, key=lambda k: self._buckets[k][-1] if self._buckets[k] else 0.0)
                    self._buckets.pop(oldest_key, None)

            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self._max_events:
                return False
            dq.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


failure_audit_limiter = _FailureAuditRateLimiter()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime) -> datetime:
    """Treat naive timestamps returned by SQLite as UTC; convert aware timestamps to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_db_credential_token(raw_token: str) -> bool:
    """Return True if token uses the SMRITI database credential prefix."""
    return isinstance(raw_token, str) and raw_token.startswith(TOKEN_PREFIX_MARKER)


def hash_credential_secret(secret: str) -> str:
    """Compute SHA-256 hex digest of a high-entropy credential secret."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def generate_credential_material() -> Tuple[str, str, str]:
    """Generate (key_prefix, secret_hash, plaintext_token) using CSPRNG entropy."""
    key_id = secrets.token_hex(6)  # 12 hex chars
    secret = secrets.token_urlsafe(32)  # 256-bit entropy (43 base64url chars)
    key_prefix = f"{TOKEN_PREFIX_MARKER}{key_id}"
    plaintext_token = f"{key_prefix}.{secret}"
    return key_prefix, hash_credential_secret(secret), plaintext_token


def parse_credential_token(raw_token: str) -> Optional[Tuple[str, str]]:
    """Validate token structure and return (key_prefix, secret) without touching the DB."""
    if not isinstance(raw_token, str):
        return None
    match = TOKEN_REGEX.match(raw_token)
    if not match:
        return None
    key_id, secret = match.group(1), match.group(2)
    return f"{TOKEN_PREFIX_MARKER}{key_id}", secret


def _normalize_id_allowlist(raw_ids: Optional[Iterable[str]], field_name: str) -> Optional[list[str]]:
    if raw_ids is None:
        return None
    cleaned = []
    seen = set()
    for item in raw_ids:
        if not isinstance(item, str) or not item.strip():
            raise CredentialValidationError(f"{field_name} must contain only non-empty string IDs.")
        val = item.strip()
        if val not in seen:
            seen.add(val)
            cleaned.append(val)
    if not cleaned:
        raise CredentialValidationError(f"{field_name} cannot be empty when explicitly specified.")
    return cleaned


def _normalize_scopes(scopes: Sequence[str]) -> list[str]:
    if not scopes:
        raise CredentialValidationError("At least one permission scope must be specified.")
    normalized = []
    seen = set()
    for scope in scopes:
        if not isinstance(scope, str):
            raise CredentialValidationError("Scopes must be strings.")
        val = scope.strip().lower()
        if val not in SUPPORTED_SCOPES:
            supported = ", ".join(sorted(SUPPORTED_SCOPES))
            raise CredentialValidationError(
                f"Unsupported scope {scope!r}. Supported scopes are: {supported}."
            )
        if val not in seen:
            seen.add(val)
            normalized.append(val)
    return normalized


def record_independent_audit_event(
    action: str,
    entity_type: str,
    entity_id: str,
    details: Dict[str, Any],
    actor_user_id: Optional[str] = None,
    credential_id: Optional[str] = None,
    session_factory: Optional[Callable[[], Session]] = None,
    rate_limit_subject: Optional[str] = None,
) -> bool:
    """Persist a security audit row in a dedicated short-lived session.

    Never raises or grants access on failure, and never touches caller transactions.
    """
    reason = str(details.get("reason", "unspecified"))
    if action in ("auth_failed", "authz_denied"):
        subject = rate_limit_subject or entity_id or "unknown"
        if not failure_audit_limiter.allow(action, reason, subject):
            return False

    factory = session_factory or SessionLocal
    audit_db: Optional[Session] = None
    try:
        audit_db = factory()
        audit_db.add(
            AuditLog(
                entity_type=entity_type,
                entity_id=entity_id,
                action=action,
                actor_user_id=actor_user_id,
                credential_id=credential_id,
                details=details,
            )
        )
        audit_db.commit()
        return True
    except Exception:
        if audit_db is not None:
            try:
                audit_db.rollback()
            except Exception:
                pass
        logger.warning("Failed to persist independent security audit event (action=%s)", action)
        return False
    finally:
        if audit_db is not None:
            try:
                audit_db.close()
            except Exception:
                pass


def record_read_access_event(
    auth_context: AuthContext,
    operation: str,
    workspace_id: Optional[str] = None,
    project_id: Optional[str] = None,
    audit_to_db: bool = False,
    session_factory: Optional[Callable[[], Session]] = None,
) -> None:
    """Emit structured log for successful reads; write DB audit only when explicitly opted in."""
    logger.info(
        "smriti.read_access user_id=%s credential_id=%s key_prefix=%s legacy=%s operation=%s workspace_id=%s project_id=%s",
        auth_context.user_id,
        auth_context.credential_id,
        auth_context.key_prefix,
        auth_context.is_legacy_env,
        operation,
        workspace_id,
        project_id,
    )
    if not audit_to_db:
        return

    details: Dict[str, Any] = {
        "operation": operation,
        "workspace_id": workspace_id,
        "project_id": project_id,
        "legacy_env": auth_context.is_legacy_env,
    }
    record_independent_audit_event(
        action="read_access",
        entity_type="workspace" if workspace_id else "user",
        entity_id=workspace_id or auth_context.user_id,
        details=details,
        actor_user_id=auth_context.user_id,
        credential_id=auth_context.credential_id,
        session_factory=session_factory,
    )


def create_credential(
    db: Session,
    user_id: str,
    label: str,
    scopes: Sequence[str] = ("read",),
    expires_at: Optional[datetime] = None,
    allowed_workspace_ids: Optional[Iterable[str]] = None,
    allowed_project_ids: Optional[Iterable[str]] = None,
    actor_user_id: Optional[str] = None,
) -> Tuple[ApiCredential, str]:
    """Create a hashed, provider-neutral API credential and emit a creation audit record.

    Returns (ApiCredential, plaintext_token). The plaintext token is never stored.
    Validates that all explicitly listed workspace and project IDs belong to user_id.
    """
    clean_label = (label or "").strip()
    if not clean_label or len(clean_label) > 128:
        raise CredentialValidationError("Credential label must be a non-empty string up to 128 characters.")

    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise CredentialValidationError(f"User '{user_id}' does not exist.")

    norm_scopes = _normalize_scopes(scopes)

    normalized_expiry: Optional[datetime] = None
    if expires_at is not None:
        if expires_at.tzinfo is None:
            raise CredentialValidationError("expires_at must be a timezone-aware UTC datetime.")
        normalized_expiry = expires_at.astimezone(timezone.utc)
        if normalized_expiry <= _utcnow():
            raise CredentialValidationError("expires_at must be in the future.")

    norm_ws_ids = _normalize_id_allowlist(allowed_workspace_ids, "allowed_workspace_ids")
    if norm_ws_ids is not None:
        owned_ws_rows = (
            db.query(Workspace.id)
            .filter(Workspace.user_id == user_id, Workspace.id.in_(norm_ws_ids))
            .all()
        )
        owned_ws_set = {row[0] for row in owned_ws_rows}
        if owned_ws_set != set(norm_ws_ids):
            raise CredentialValidationError(
                "One or more allowed_workspace_ids do not exist or are not owned by the target user."
            )

    norm_proj_ids = _normalize_id_allowlist(allowed_project_ids, "allowed_project_ids")
    if norm_proj_ids is not None:
        proj_q = (
            db.query(Project.id, Project.workspace_id)
            .join(Workspace, Project.workspace_id == Workspace.id)
            .filter(Workspace.user_id == user_id, Project.id.in_(norm_proj_ids))
        )
        if norm_ws_ids is not None:
            proj_q = proj_q.filter(Project.workspace_id.in_(norm_ws_ids))
        valid_proj_ids = {row[0] for row in proj_q.all()}
        if valid_proj_ids != set(norm_proj_ids):
            raise CredentialValidationError(
                "One or more allowed_project_ids do not exist, are not owned by the target user, "
                "or fall outside allowed_workspace_ids."
            )

    key_prefix, secret_hash, plaintext_token = generate_credential_material()
    credential = ApiCredential(
        user_id=user_id,
        label=clean_label,
        key_prefix=key_prefix,
        secret_hash=secret_hash,
        scopes=norm_scopes,
        allowed_workspace_ids=norm_ws_ids,
        allowed_project_ids=norm_proj_ids,
        expires_at=normalized_expiry,
    )
    db.add(credential)
    db.flush()

    db.add(
        AuditLog(
            entity_type="api_credential",
            entity_id=credential.id,
            action="credential_created",
            actor_user_id=actor_user_id or user_id,
            credential_id=credential.id,
            details={
                "key_prefix": key_prefix,
                "label": clean_label,
                "scopes": norm_scopes,
                "workspace_restricted": norm_ws_ids is not None,
                "project_restricted": norm_proj_ids is not None,
                "has_expiration": normalized_expiry is not None,
            },
        )
    )
    db.commit()
    db.refresh(credential)
    return credential, plaintext_token


def revoke_credential(
    db: Session,
    credential_id: str,
    actor_user_id: str,
) -> ApiCredential:
    """Revoke a credential owned by actor_user_id and emit a revocation audit record."""
    credential = (
        db.query(ApiCredential)
        .filter(ApiCredential.id == credential_id, ApiCredential.user_id == actor_user_id)
        .first()
    )
    if not credential:
        raise CredentialNotFoundError(f"Credential '{credential_id}' not found.")

    if credential.revoked_at is None:
        credential.revoked_at = _utcnow()
        db.add(
            AuditLog(
                entity_type="api_credential",
                entity_id=credential.id,
                action="credential_revoked",
                actor_user_id=actor_user_id,
                credential_id=credential.id,
                details={
                    "key_prefix": credential.key_prefix,
                    "label": credential.label,
                },
            )
        )
        db.commit()
        db.refresh(credential)
    return credential


def authenticate_bearer_token(
    db: Session,
    raw_token: str,
    required_scope: Optional[str] = None,
    audit_session_factory: Optional[Callable[[], Session]] = None,
    source_label: str = "api",
) -> AuthContext:
    """Authenticate a `smk_<key_id>.<secret>` token directly against the database.

    No authorization caching is performed, so revocations and expirations take effect
    immediately on the next request.
    """
    parsed = parse_credential_token(raw_token)
    if parsed is None:
        record_independent_audit_event(
            action="auth_failed",
            entity_type="api_credential",
            entity_id="malformed",
            details={"reason": "malformed_token", "source": source_label},
            session_factory=audit_session_factory,
            rate_limit_subject=source_label,
        )
        raise AuthenticationError("Invalid authentication token.")

    key_prefix, secret = parsed
    with db.no_autoflush:
        credential = (
            db.query(ApiCredential)
            .filter(ApiCredential.key_prefix == key_prefix)
            .first()
        )
    if credential is None:
        record_independent_audit_event(
            action="auth_failed",
            entity_type="api_credential",
            entity_id=key_prefix,
            details={"reason": "unknown_key_prefix", "key_prefix": key_prefix, "source": source_label},
            session_factory=audit_session_factory,
            rate_limit_subject=key_prefix,
        )
        raise AuthenticationError("Invalid authentication token.")

    provided_hash = hash_credential_secret(secret)
    if not secrets.compare_digest(provided_hash, credential.secret_hash):
        record_independent_audit_event(
            action="auth_failed",
            entity_type="api_credential",
            entity_id=credential.id,
            details={"reason": "invalid_secret", "key_prefix": key_prefix, "source": source_label},
            actor_user_id=credential.user_id,
            credential_id=credential.id,
            session_factory=audit_session_factory,
            rate_limit_subject=key_prefix,
        )
        raise AuthenticationError("Invalid authentication token.")

    if credential.revoked_at is not None:
        record_independent_audit_event(
            action="auth_failed",
            entity_type="api_credential",
            entity_id=credential.id,
            details={"reason": "credential_revoked", "key_prefix": key_prefix, "source": source_label},
            actor_user_id=credential.user_id,
            credential_id=credential.id,
            session_factory=audit_session_factory,
            rate_limit_subject=key_prefix,
        )
        raise AuthenticationError("Authentication token has been revoked.")

    if credential.expires_at is not None and _ensure_utc(credential.expires_at) <= _utcnow():
        record_independent_audit_event(
            action="auth_failed",
            entity_type="api_credential",
            entity_id=credential.id,
            details={"reason": "credential_expired", "key_prefix": key_prefix, "source": source_label},
            actor_user_id=credential.user_id,
            credential_id=credential.id,
            session_factory=audit_session_factory,
            rate_limit_subject=key_prefix,
        )
        raise AuthenticationError("Authentication token has expired.")

    with db.no_autoflush:
        user = db.query(User).filter(User.id == credential.user_id).first()
    if user is None:
        record_independent_audit_event(
            action="auth_failed",
            entity_type="api_credential",
            entity_id=credential.id,
            details={"reason": "user_missing", "key_prefix": key_prefix, "source": source_label},
            credential_id=credential.id,
            session_factory=audit_session_factory,
            rate_limit_subject=key_prefix,
        )
        raise AuthenticationError("Invalid authentication token.")

    scopes = frozenset(s.strip().lower() for s in (credential.scopes or []) if isinstance(s, str))
    allowed_ws = frozenset(credential.allowed_workspace_ids) if credential.allowed_workspace_ids is not None else None
    allowed_proj = frozenset(credential.allowed_project_ids) if credential.allowed_project_ids is not None else None

    ctx = AuthContext(
        user_id=user.id,
        credential_id=credential.id,
        key_prefix=credential.key_prefix,
        label=credential.label,
        scopes=scopes,
        allowed_workspace_ids=allowed_ws,
        allowed_project_ids=allowed_proj,
        is_legacy_env=False,
    )

    if required_scope and not ctx.has_scope(required_scope):
        record_independent_audit_event(
            action="authz_denied",
            entity_type="api_credential",
            entity_id=credential.id,
            details={
                "reason": "insufficient_scope",
                "required_scope": required_scope,
                "key_prefix": key_prefix,
                "source": source_label,
            },
            actor_user_id=user.id,
            credential_id=credential.id,
            session_factory=audit_session_factory,
            rate_limit_subject=f"{key_prefix}:{required_scope}",
        )
        raise AuthorizationError(f"Credential lacks required scope '{required_scope}'.")

    return ctx
