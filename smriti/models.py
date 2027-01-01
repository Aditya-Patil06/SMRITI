from datetime import datetime, timezone
import uuid
from sqlalchemy import (
    create_engine, Column, String, Text, Float, DateTime, Boolean, ForeignKey, JSON, Integer, UniqueConstraint, Index, CheckConstraint
)
try:
    from pgvector.sqlalchemy import Vector
    HAS_PGVECTOR = True
except ImportError:
    HAS_PGVECTOR = False

from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from smriti.config import normalize_database_url, settings

Base = declarative_base()

PROJECT_FK = "projects.id"
MEMORIES_FK = "memories.id"
WORKSPACES_FK = "workspaces.id"
UTCDateTime = DateTime(timezone=True)


def utcnow():
    return datetime.now(timezone.utc)


def generate_uuid():
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"
    id = Column(String(64), primary_key=True, default=generate_uuid)
    username = Column(String(128), unique=True, nullable=False)
    email = Column(String(256), nullable=True)
    created_at = Column(UTCDateTime, default=utcnow)

    workspaces = relationship("Workspace", back_populates="user", cascade="all, delete-orphan")
    provider_accounts = relationship("ProviderAccount", back_populates="user", cascade="all, delete-orphan")


class Workspace(Base):
    __tablename__ = "workspaces"
    __table_args__ = (
        Index("ix_workspaces_user_id", "user_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    user_id = Column(String(64), ForeignKey("users.id"), nullable=False)
    name = Column(String(128), nullable=False)  # Personal, Work, Research, etc.
    description = Column(Text, nullable=True)
    is_default = Column(Boolean, default=False)
    created_at = Column(UTCDateTime, default=utcnow)

    user = relationship("User", back_populates="workspaces")
    projects = relationship("Project", back_populates="workspace", cascade="all, delete-orphan")
    memories = relationship("Memory", back_populates="workspace", cascade="all, delete-orphan")


class ProviderAccount(Base):
    __tablename__ = "provider_accounts"
    __table_args__ = (
        Index("ix_provider_accounts_user_id", "user_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    user_id = Column(String(64), ForeignKey("users.id"), nullable=False)
    provider = Column(String(64), nullable=False)  # chatgpt, claude, gemini, generic
    account_label = Column(String(128), nullable=False)  # Personal, College, Work
    auth_metadata = Column(JSON, default=dict)
    is_active = Column(Boolean, default=True)
    created_at = Column(UTCDateTime, default=utcnow)

    user = relationship("User", back_populates="provider_accounts")
    conversations = relationship("Conversation", back_populates="provider_account")


class Conversation(Base):
    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_provider_account_id", "provider_account_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    provider_account_id = Column(String(64), ForeignKey("provider_accounts.id"), nullable=True)
    external_id = Column(String(256), nullable=True)  # Provider's native conversation ID
    title = Column(String(512), nullable=False, default="Untitled Conversation")
    created_at = Column(UTCDateTime, default=utcnow)
    updated_at = Column(UTCDateTime, default=utcnow)
    is_deleted_source = Column(Boolean, default=False)
    raw_metadata = Column(JSON, default=dict)

    provider_account = relationship("ProviderAccount", back_populates="conversations")
    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan", order_by="Message.sequence_index")


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        Index("ix_messages_conversation_id", "conversation_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    conversation_id = Column(String(64), ForeignKey("conversations.id"), nullable=False)
    external_id = Column(String(256), nullable=True)
    role = Column(String(32), nullable=False)  # user, assistant, system, tool
    content = Column(Text, nullable=False)
    sequence_index = Column(Float, default=0.0)
    created_at = Column(UTCDateTime, default=utcnow)
    raw_metadata = Column(JSON, default=dict)

    conversation = relationship("Conversation", back_populates="messages")
    memories = relationship("Memory", back_populates="source_message")


class Project(Base):
    __tablename__ = "projects"
    __table_args__ = (
        Index("ix_projects_workspace_id", "workspace_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    workspace_id = Column(String(64), ForeignKey(WORKSPACES_FK), nullable=False)
    name = Column(String(256), nullable=False)
    description = Column(Text, nullable=True)
    goal = Column(Text, nullable=True)
    status = Column(String(64), default="active")  # active, completed, paused, archived
    architecture_overview = Column(Text, nullable=True)
    tech_stack = Column(JSON, default=list)  # list of strings
    constraints = Column(JSON, default=list)
    created_at = Column(UTCDateTime, default=utcnow)
    updated_at = Column(UTCDateTime, default=utcnow)
    last_confirmed_at = Column(UTCDateTime, nullable=True, default=None)

    workspace = relationship("Workspace", back_populates="projects")
    memories = relationship("Memory", back_populates="project")
    tasks = relationship("Task", back_populates="project", cascade="all, delete-orphan")
    milestones = relationship("Milestone", back_populates="project", cascade="all, delete-orphan")


class Task(Base):
    __tablename__ = "tasks"
    __table_args__ = (
        Index("ix_tasks_project_id", "project_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    project_id = Column(String(64), ForeignKey(PROJECT_FK), nullable=False)
    title = Column(String(512), nullable=False)
    description = Column(Text, nullable=True)
    status = Column(String(64), default="todo")  # todo, in_progress, completed, blocked
    priority = Column(String(32), default="medium")  # low, medium, high, critical
    due_date = Column(UTCDateTime, nullable=True)
    created_at = Column(UTCDateTime, default=utcnow)
    updated_at = Column(UTCDateTime, default=utcnow)

    project = relationship("Project", back_populates="tasks")


class Milestone(Base):
    __tablename__ = "milestones"
    __table_args__ = (
        Index("ix_milestones_project_id", "project_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    project_id = Column(String(64), ForeignKey(PROJECT_FK), nullable=False)
    title = Column(String(256), nullable=False)
    description = Column(Text, nullable=True)
    milestone_type = Column(String(64), nullable=False)  # project_created, architecture_decided, technology_selected, feature_completed, phase_completed
    evidence_memory_id = Column(String(64), ForeignKey(MEMORIES_FK), nullable=True)
    reached_at = Column(UTCDateTime, default=utcnow)
    created_at = Column(UTCDateTime, default=utcnow)

    project = relationship("Project", back_populates="milestones")
    evidence_memory = relationship("Memory")


class Memory(Base):
    __tablename__ = "memories"
    __table_args__ = (
        Index("ix_memories_project_id", "project_id"),
        Index("ix_memories_workspace_status", "workspace_id", "status"),
        Index("ix_memories_workspace_project_status", "workspace_id", "project_id", "status"),
        Index("ix_memories_created_at", "created_at"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    workspace_id = Column(String(64), ForeignKey(WORKSPACES_FK), nullable=False)
    project_id = Column(String(64), ForeignKey(PROJECT_FK), nullable=True)
    source_message_id = Column(String(64), ForeignKey("messages.id"), nullable=True)
    source_conversation_id = Column(String(64), nullable=True)

    memory_type = Column(String(64), nullable=False)  # decision, task, problem, solution, technology, concept, constraint, fact, status_change
    statement = Column(Text, nullable=False)
    rationale = Column(Text, nullable=True)
    structured_claim = Column(JSON, nullable=True)  # {"subject": "...", "predicate": "...", "object": "...", "scope": {...}}
    details = Column(JSON, default=dict)

    # Status: active, superseded, conflicting, deprecated, source_unavailable, forgotten, review_required
    status = Column(String(64), default="active")
    confidence = Column(Float, default=1.0)
    extraction_method = Column(String(64), default="rule_heuristic")  # rule_heuristic, llm, user_explicit

    version = Column(Float, default=1.0)
    superseded_by_id = Column(String(64), nullable=True)

    created_at = Column(UTCDateTime, default=utcnow)
    updated_at = Column(UTCDateTime, default=utcnow)
    last_confirmed_at = Column(UTCDateTime, default=utcnow)
    # Optional temporal validity metadata (NULL on legacy/unbounded memories)
    valid_from = Column(UTCDateTime, nullable=True, default=None)
    valid_until = Column(UTCDateTime, nullable=True, default=None)
    stale_after = Column(UTCDateTime, nullable=True, default=None)

    workspace = relationship("Workspace", back_populates="memories")
    project = relationship("Project", back_populates="memories")
    source_message = relationship("Message", back_populates="memories")
    versions = relationship("MemoryVersion", back_populates="memory", cascade="all, delete-orphan")


class MemoryVersion(Base):
    __tablename__ = "memory_versions"
    __table_args__ = (
        Index("ix_memory_versions_memory_id", "memory_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    memory_id = Column(String(64), ForeignKey(MEMORIES_FK), nullable=False)
    version_number = Column(Float, nullable=False)
    statement = Column(Text, nullable=False)
    rationale = Column(Text, nullable=True)
    structured_claim = Column(JSON, nullable=True)
    details = Column(JSON, default=dict)
    status = Column(String(64), nullable=False)
    change_reason = Column(String(256), nullable=True)
    created_at = Column(UTCDateTime, default=utcnow)

    memory = relationship("Memory", back_populates="versions")


class RelationshipEdge(Base):
    __tablename__ = "relationship_edges"
    __table_args__ = (
        Index("ix_relationship_edges_workspace_id", "workspace_id"),
        Index("ix_relationship_edges_workspace_source", "workspace_id", "source_type", "source_id"),
        Index("ix_relationship_edges_workspace_target", "workspace_id", "target_type", "target_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    # Nullable for safe migration of legacy/ambiguous edges whose workspace cannot be proven deterministically.
    workspace_id = Column(String(64), ForeignKey(WORKSPACES_FK), nullable=True)
    source_type = Column(String(64), nullable=False)  # memory, project, conversation, technology, etc.
    source_id = Column(String(64), nullable=False)
    relation = Column(String(64), nullable=False)    # CONTAINS, DISCUSSES, MENTIONS, PRODUCED, RELATED_TO, HAS_SOLUTION, DEPENDS_ON, CONTINUES, DERIVED_FROM, BELONGS_TO, SUPERSEDES, CONFLICTS_WITH, CONFIRMED_BY
    target_type = Column(String(64), nullable=False)
    target_id = Column(String(64), nullable=False)
    properties = Column(JSON, default=dict)
    created_at = Column(UTCDateTime, default=utcnow)


class ApiCredential(Base):
    __tablename__ = "api_credentials"
    __table_args__ = (
        Index("ix_api_credentials_user_id", "user_id"),
        Index("ix_api_credentials_key_prefix", "key_prefix", unique=True),
        Index("ix_api_credentials_revoked_at", "revoked_at"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    user_id = Column(String(64), ForeignKey("users.id"), nullable=False)
    label = Column(String(128), nullable=False)
    key_prefix = Column(String(24), nullable=False, unique=True)
    secret_hash = Column(String(64), nullable=False)  # SHA-256 hex digest only; never plaintext
    scopes = Column(JSON, nullable=False, default=lambda: ["read"])
    allowed_workspace_ids = Column(JSON, nullable=True)  # None = all workspaces owned by user_id
    allowed_project_ids = Column(JSON, nullable=True)    # None = all projects in allowed workspaces
    created_at = Column(UTCDateTime, nullable=False, default=utcnow)
    expires_at = Column(UTCDateTime, nullable=True)
    revoked_at = Column(UTCDateTime, nullable=True)
    last_used_at = Column(UTCDateTime, nullable=True)

    user = relationship("User")


class WorkspaceShare(Base):
    __tablename__ = "workspace_shares"
    __table_args__ = (
        CheckConstraint("source_workspace_id != target_workspace_id", name="ck_workspace_shares_distinct_ws"),
        Index("ix_workspace_shares_source_ws", "source_workspace_id"),
        Index("ix_workspace_shares_target_active", "target_workspace_id", "revoked_at"),
        Index("ix_workspace_shares_created_by", "created_by_user_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    source_workspace_id = Column(String(64), ForeignKey(WORKSPACES_FK), nullable=False)
    target_workspace_id = Column(String(64), ForeignKey(WORKSPACES_FK), nullable=False)
    created_by_user_id = Column(String(64), ForeignKey("users.id"), nullable=False)
    label = Column(String(128), nullable=False)
    permission = Column(String(32), nullable=False, default="read")
    expose_source_workspace_id = Column(Boolean, nullable=False, default=False)
    created_at = Column(UTCDateTime, nullable=False, default=utcnow)
    expires_at = Column(UTCDateTime, nullable=True, default=None)
    revoked_at = Column(UTCDateTime, nullable=True, default=None)

    items = relationship("WorkspaceShareItem", back_populates="share", cascade="all, delete-orphan")
    edges = relationship("WorkspaceShareEdge", back_populates="share", cascade="all, delete-orphan")


class WorkspaceShareItem(Base):
    __tablename__ = "workspace_share_items"
    __table_args__ = (
        UniqueConstraint("share_id", "memory_id", name="uq_workspace_share_items_pair"),
        Index("ix_workspace_share_items_share_id", "share_id"),
        Index("ix_workspace_share_items_memory_id", "memory_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    share_id = Column(String(64), ForeignKey("workspace_shares.id", ondelete="CASCADE"), nullable=False)
    memory_id = Column(String(64), ForeignKey(MEMORIES_FK, ondelete="CASCADE"), nullable=False)
    created_at = Column(UTCDateTime, nullable=False, default=utcnow)

    share = relationship("WorkspaceShare", back_populates="items")


class WorkspaceShareEdge(Base):
    __tablename__ = "workspace_share_edges"
    __table_args__ = (
        UniqueConstraint("share_id", "edge_id", name="uq_workspace_share_edges_pair"),
        Index("ix_workspace_share_edges_share_id", "share_id"),
        Index("ix_workspace_share_edges_edge_id", "edge_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    share_id = Column(String(64), ForeignKey("workspace_shares.id", ondelete="CASCADE"), nullable=False)
    edge_id = Column(String(64), ForeignKey("relationship_edges.id", ondelete="CASCADE"), nullable=False)
    created_at = Column(UTCDateTime, nullable=False, default=utcnow)

    share = relationship("WorkspaceShare", back_populates="edges")


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_entity", "entity_type", "entity_id"),
        Index("ix_audit_logs_created_at", "created_at"),
        Index("ix_audit_logs_actor_user_id", "actor_user_id"),
        Index("ix_audit_logs_credential_id", "credential_id"),
    )
    id = Column(String(64), primary_key=True, default=generate_uuid)
    entity_type = Column(String(64), nullable=False)
    entity_id = Column(String(64), nullable=False)
    action = Column(String(64), nullable=False)  # create, update, delete, supersede, resolve_conflict, confirm, credential_created, credential_revoked, auth_failed, authz_denied, read_access
    actor_user_id = Column(String(64), ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    credential_id = Column(String(64), ForeignKey("api_credentials.id", ondelete="SET NULL"), nullable=True)
    details = Column(JSON, default=dict)
    created_at = Column(UTCDateTime, default=utcnow)


from sqlalchemy.types import TypeDecorator
class VectorType(TypeDecorator):
    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == 'postgresql' and HAS_PGVECTOR:
            return dialect.type_descriptor(Vector())
        else:
            return dialect.type_descriptor(JSON())


class EmbeddingMetadata(Base):
    __tablename__ = "embedding_metadata"
    id = Column(String(64), primary_key=True, default=generate_uuid)
    memory_id = Column(String(64), ForeignKey(MEMORIES_FK, ondelete="CASCADE"), nullable=False)
    model_name = Column(String(128), nullable=False)
    model_version = Column(String(64), nullable=False)
    embedding_dimension = Column(Integer, nullable=False)
    content_hash = Column(String(64), nullable=False)

    embedding = Column(VectorType, nullable=True)

    created_at = Column(UTCDateTime, default=utcnow)

    __table_args__ = (
        UniqueConstraint('memory_id', 'model_name', 'model_version', 'content_hash', name='uix_embedding_idempotency'),
    )


def build_engine_kwargs(database_url: str, cfg=settings) -> dict:
    """Build dialect-appropriate SQLAlchemy create_engine keyword arguments.

    PostgreSQL-specific pool settings are never applied to SQLite engines.
    """
    normalized = normalize_database_url(database_url)
    if normalized.startswith("sqlite"):
        return {"connect_args": {"check_same_thread": False}}
    if normalized.startswith("postgresql"):
        return {
            "pool_pre_ping": cfg.db_pool_pre_ping,
            "pool_size": cfg.db_pool_size,
            "max_overflow": cfg.db_max_overflow,
            "pool_timeout": cfg.db_pool_timeout,
            "pool_recycle": cfg.db_pool_recycle,
            "connect_args": {"connect_timeout": cfg.db_connect_timeout},
        }
    return {}


# Engine and session initialization
effective_database_url = normalize_database_url(settings.database_url)
engine = create_engine(effective_database_url, **build_engine_kwargs(effective_database_url, settings))
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    Base.metadata.create_all(bind=engine)
    # Seed default user and workspace if empty
    db = SessionLocal()
    try:
        user = db.query(User).first()
        if not user:
            user = User(id="default-user", username="smriti_user", email="user@smriti.local")
            db.add(user)
            db.commit()
            db.refresh(user)

        workspace = db.query(Workspace).filter_by(user_id=user.id).first()
        if not workspace:
            workspace = Workspace(
                id="default-workspace",
                user_id=user.id,
                name="Personal Workspace",
                description="Default local personal memory space",
                is_default=True
            )
            db.add(workspace)
            db.commit()
    finally:
        db.close()
