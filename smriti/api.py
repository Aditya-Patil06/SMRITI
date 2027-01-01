from fastapi import FastAPI, Depends, HTTPException, Query, UploadFile, File, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone
import json

from smriti.config import settings
from smriti.models import (
    init_db, get_db, User, Workspace, ProviderAccount,
    Conversation, Message, Project, Task, Milestone, Memory, MemoryVersion, RelationshipEdge, AuditLog
)
from smriti.schemas import (
    UserRead, WorkspaceRead, WorkspaceCreate,
    ProviderAccountRead, ProviderAccountCreate,
    ConversationRead, ConversationCreate, MessageRead,
    ProjectRead, ProjectCreate, TaskRead, TaskCreate,
    MilestoneRead,
    MemoryRead, MemoryCreate, MemoryUpdate,
    ProvenanceExplanation, PortableContextPackage,
    GraphData, SearchResultItem
)
from smriti.importers import registry as importer_registry
from smriti.extraction import MemoryExtractor, HybridExtractionEngine, ClaimNormalizer
from smriti.project_intelligence import project_intelligence_service
from smriti.vector_store import vector_store
from smriti.graph import KnowledgeGraphService, graph_service
from smriti.retrieval import retrieval_engine
from smriti.context_engine import context_engine
from smriti.memory_manager import memory_manager
from smriti.providers.adapters import provider_registry
from smriti.canonical_export import canonical_export_engine

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    from smriti.models import SessionLocal
    db = SessionLocal()
    try:
        graph_service.sync_from_db(db)
        vector_store.rebuild_from_db(db)
    finally:
        db.close()
    yield

app = FastAPI(
    title="Project SMRITI Memory Core API",
    description="Persistent, portable personal AI memory layer for connecting knowledge across AI platforms.",
    version="0.1.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

extractor = MemoryExtractor()
hybrid_extractor = HybridExtractionEngine(heuristic_extractor=extractor, llm_extractor=None)

# --- Global Exception Handling ---
@app.exception_handler(ValueError)
def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc), "type": "ValueError"}
    )

# --- Health Check ---
@app.get("/api/v1/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Project SMRITI Memory Core",
        "version": "0.1.0",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

# --- Workspaces ---
@app.get("/api/v1/workspaces", response_model=List[WorkspaceRead])
def list_workspaces(user_id: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Workspace)
    if user_id:
        q = q.filter(Workspace.user_id == user_id)
    return q.all()

@app.post("/api/v1/workspaces", response_model=WorkspaceRead, status_code=status.HTTP_201_CREATED)
def create_workspace(data: WorkspaceCreate, db: Session = Depends(get_db)):
    target_user_id = data.user_id or "default-user"
    user = db.query(User).filter(User.id == target_user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail=f"User '{target_user_id}' does not exist")

    ws = Workspace(
        user_id=target_user_id,
        name=data.name,
        description=data.description,
        is_default=data.is_default
    )
    db.add(ws)
    db.commit()
    db.refresh(ws)
    return ws

# --- Provider Accounts ---
@app.get("/api/v1/accounts", response_model=List[ProviderAccountRead])
def list_provider_accounts(user_id: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(ProviderAccount)
    if user_id:
        q = q.filter(ProviderAccount.user_id == user_id)
    return q.all()

@app.post("/api/v1/accounts", response_model=ProviderAccountRead, status_code=status.HTTP_201_CREATED)
def create_provider_account(data: ProviderAccountCreate, db: Session = Depends(get_db)):
    target_user_id = data.user_id or "default-user"
    user = db.query(User).filter(User.id == target_user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail=f"User '{target_user_id}' does not exist")

    account = ProviderAccount(
        user_id=target_user_id,
        provider=data.provider,
        account_label=data.account_label,
        auth_metadata=data.auth_metadata or {},
        is_active=data.is_active
    )
    db.add(account)
    db.commit()
    db.refresh(account)
    return account

# --- Projects ---
@app.get("/api/v1/projects", response_model=List[ProjectRead])
def list_projects(workspace_id: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Project)
    if workspace_id:
        q = q.filter(Project.workspace_id == workspace_id)
    return q.all()

@app.post("/api/v1/projects", response_model=ProjectRead, status_code=status.HTTP_201_CREATED)
def create_project(data: ProjectCreate, db: Session = Depends(get_db)):
    ws_id = data.workspace_id or "default-workspace"
    ws = db.query(Workspace).filter(Workspace.id == ws_id).first()
    if not ws:
        raise HTTPException(status_code=404, detail=f"Workspace '{ws_id}' not found")

    if data.user_id and ws.user_id != data.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"User '{data.user_id}' does not own workspace '{ws_id}'"
        )

    proj = Project(
        workspace_id=ws_id,
        name=data.name,
        description=data.description,
        goal=data.goal,
        status=data.status,
        architecture_overview=data.architecture_overview,
        tech_stack=data.tech_stack,
        constraints=data.constraints
    )
    db.add(proj)
    db.commit()
    db.refresh(proj)
    graph_service.sync_from_db(db)
    return proj

@app.get("/api/v1/projects/{project_id}", response_model=ProjectRead)
def get_project(project_id: str, workspace_id: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(Project).filter(Project.id == project_id)
    if workspace_id:
        q = q.filter(Project.workspace_id == workspace_id)
    proj = q.first()
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    return proj

@app.post(
    "/api/v1/projects/{project_id}/synthesize",
    responses={404: {"description": "Project not found"}}
)
def synthesize_project_state(project_id: str, db: Session = Depends(get_db)):
    try:
        synth = project_intelligence_service.synthesize_project_state(db, project_id)
        milestones = project_intelligence_service.detect_milestones(db, project_id)
        graph_service.sync_from_db(db)
        return {
            "status": "success",
            "synthesis": synth,
            "milestones_count": len(milestones)
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get(
    "/api/v1/projects/{project_id}/milestones",
    response_model=List[MilestoneRead],
    responses={404: {"description": "Project not found"}}
)
def list_project_milestones(project_id: str, db: Session = Depends(get_db)):
    proj = db.query(Project).filter(Project.id == project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    return db.query(Milestone).filter(Milestone.project_id == project_id).order_by(Milestone.reached_at.asc()).all()

# --- Tasks ---
@app.post("/api/v1/tasks", response_model=TaskRead, status_code=status.HTTP_201_CREATED)
def create_task(data: TaskCreate, db: Session = Depends(get_db)):
    proj = db.query(Project).filter(Project.id == data.project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail=f"Project '{data.project_id}' not found")

    task = Task(
        project_id=data.project_id,
        title=data.title,
        description=data.description,
        status=data.status,
        priority=data.priority,
        due_date=data.due_date
    )
    db.add(task)
    db.commit()
    db.refresh(task)
    graph_service.sync_from_db(db)
    return task

@app.patch("/api/v1/tasks/{task_id}", response_model=TaskRead)
def update_task(task_id: str, updates: Dict[str, Any], db: Session = Depends(get_db)):
    task = db.query(Task).filter(Task.id == task_id).first()
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    for k, v in updates.items():
        if hasattr(task, k):
            setattr(task, k, v)
    task.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(task)
    return task

# --- Conversations & Messages ---
@app.get("/api/v1/conversations", response_model=List[ConversationRead])
def list_conversations(
    provider_account_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    q = db.query(Conversation)
    if provider_account_id:
        q = q.filter(Conversation.provider_account_id == provider_account_id)
    return q.order_by(Conversation.updated_at.desc()).all()

@app.get("/api/v1/conversations/{conv_id}", response_model=ConversationRead)
def get_conversation(conv_id: str, db: Session = Depends(get_db)):
    c = db.query(Conversation).filter(Conversation.id == conv_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return c

@app.post("/api/v1/conversations", response_model=ConversationRead, status_code=status.HTTP_201_CREATED)
def create_conversation(data: ConversationCreate, db: Session = Depends(get_db)):
    if data.provider_account_id:
        pa = db.query(ProviderAccount).filter(ProviderAccount.id == data.provider_account_id).first()
        if not pa:
            raise HTTPException(status_code=404, detail=f"ProviderAccount '{data.provider_account_id}' not found")

    conv = Conversation(
        title=data.title,
        provider_account_id=data.provider_account_id,
        external_id=data.external_id,
        raw_metadata=data.raw_metadata or {}
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)

    for m in data.messages:
        msg = Message(
            conversation_id=conv.id,
            role=m.role,
            content=m.content,
            sequence_index=m.sequence_index,
            external_id=m.external_id,
            created_at=m.created_at or datetime.now(timezone.utc),
            raw_metadata=m.raw_metadata or {}
        )
        db.add(msg)
    db.commit()
    db.refresh(conv)
    return conv

# --- Memories ---
@app.get("/api/v1/memories", response_model=List[MemoryRead])
def list_memories(
    workspace_id: Optional[str] = None,
    project_id: Optional[str] = None,
    status: Optional[str] = None,
    memory_type: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """List non-forgotten memories with optional workspace, project, status, and type filters."""
    q = db.query(Memory).filter(Memory.status != "forgotten")
    if workspace_id:
        q = q.filter(Memory.workspace_id == workspace_id)
    if project_id:
        q = q.filter(Memory.project_id == project_id)
    if status:
        q = q.filter(Memory.status == status)
    if memory_type:
        q = q.filter(Memory.memory_type == memory_type)
    return q.order_by(Memory.updated_at.desc()).all()

def _serialize_structured_claim(claim: Any) -> Optional[Dict[str, Any]]:
    """Convert a structured claim into a dictionary or return None."""
    if claim is None:
        return None
    if hasattr(claim, "model_dump"):
        return claim.model_dump()
    if isinstance(claim, dict):
        return claim
    return dict(claim)


@app.post("/api/v1/memories", response_model=MemoryRead, status_code=status.HTTP_201_CREATED)
def create_memory(data: MemoryCreate, db: Session = Depends(get_db)):
    """Create a new memory and update the vector store and graph."""
    ws_id = data.workspace_id or "default-workspace"
    ws = db.query(Workspace).filter(Workspace.id == ws_id).first()
    if not ws:
        raise HTTPException(status_code=404, detail=f"Workspace '{ws_id}' not found")

    if data.project_id:
        proj = db.query(Project).filter(Project.id == data.project_id).first()
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project '{data.project_id}' not found")
        if proj.workspace_id != ws_id:
            raise HTTPException(status_code=400, detail="Project does not belong to specified workspace")

    extraction_method = data.extraction_method
    if not data.source_message_id and not data.source_conversation_id:
        extraction_method = "user_explicit"

    claim_data = _serialize_structured_claim(data.structured_claim)

    mem = Memory(
        workspace_id=ws_id,
        project_id=data.project_id,
        source_message_id=data.source_message_id,
        source_conversation_id=data.source_conversation_id,
        memory_type=data.memory_type,
        statement=data.statement,
        rationale=data.rationale,
        structured_claim=claim_data,
        details=data.details or {},
        status=data.status,
        confidence=data.confidence,
        extraction_method=extraction_method
    )
    db.add(mem)
    db.commit()
    db.refresh(mem)

    # Update Vector Store & Graph
    vector_store.upsert(
        mem.id,
        f"{mem.statement} {mem.rationale or ''}",
        {"workspace_id": mem.workspace_id, "project_id": mem.project_id, "status": mem.status}
    )
    graph_service.sync_from_db(db)
    return mem

@app.get("/api/v1/memories/{memory_id}/explain", response_model=ProvenanceExplanation)
def explain_memory(memory_id: str, db: Session = Depends(get_db)):
    try:
        return memory_manager.explain_memory(db, memory_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/api/v1/conflicts")
def get_conflicts(
    workspace_id: str = "default-workspace",
    project_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    return memory_manager.get_conflicts(db, workspace_id, project_id)

@app.post(
    "/api/v1/conflicts/resolve",
    responses={400: {"description": "Invalid conflict resolution request"}}
)
def resolve_conflict_flow(
    memory_id: str = Query(...),
    resolution_action: str = Query(..., description="keep_active, keep_both, supersede, deprecate, or forget"),
    paired_memory_id: Optional[str] = None,
    superseded_by_id: Optional[str] = None,
    reason: Optional[str] = None,
    db: Session = Depends(get_db)
):
    try:
        mem = memory_manager.resolve_conflict(
            db=db,
            memory_id=memory_id,
            resolution_action=resolution_action,
            superseded_by_id=superseded_by_id,
            paired_memory_id=paired_memory_id,
            reason=reason
        )
        if mem.status == "forgotten":
            vector_store.delete(mem.id)
        else:
            vector_store.upsert(
                mem.id,
                f"{mem.statement} {mem.rationale or ''}",
                {"workspace_id": mem.workspace_id, "project_id": mem.project_id, "status": mem.status}
            )

        if paired_memory_id:
            paired_mem = db.query(Memory).filter(Memory.id == paired_memory_id).first()
            if paired_mem:
                if paired_mem.status == "forgotten":
                    vector_store.delete(paired_mem.id)
                else:
                    vector_store.upsert(
                        paired_mem.id,
                        f"{paired_mem.statement} {paired_mem.rationale or ''}",
                        {"workspace_id": paired_mem.workspace_id, "project_id": paired_mem.project_id, "status": paired_mem.status}
                    )

        graph_service.sync_from_db(db)
        return {"status": "success", "resolved_memory": mem.id, "action": resolution_action}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/memories/{memory_id}/resolve", response_model=MemoryRead)
def resolve_memory_conflict(
    memory_id: str,
    resolution_action: str = Query(..., description="keep_active, keep_both, supersede, deprecate, or forget"),
    paired_memory_id: Optional[str] = None,
    superseded_by_id: Optional[str] = None,
    reason: Optional[str] = None,
    db: Session = Depends(get_db)
):
    try:
        mem = memory_manager.resolve_conflict(
            db=db,
            memory_id=memory_id,
            resolution_action=resolution_action,
            superseded_by_id=superseded_by_id,
            paired_memory_id=paired_memory_id,
            reason=reason
        )
        if mem.status == "forgotten":
            vector_store.delete(mem.id)
        else:
            vector_store.upsert(
                mem.id,
                f"{mem.statement} {mem.rationale or ''}",
                {"workspace_id": mem.workspace_id, "project_id": mem.project_id, "status": mem.status}
            )

        if paired_memory_id:
            paired_mem = db.query(Memory).filter(Memory.id == paired_memory_id).first()
            if paired_mem:
                if paired_mem.status == "forgotten":
                    vector_store.delete(paired_mem.id)
                else:
                    vector_store.upsert(
                        paired_mem.id,
                        f"{paired_mem.statement} {paired_mem.rationale or ''}",
                        {"workspace_id": paired_mem.workspace_id, "project_id": paired_mem.project_id, "status": paired_mem.status}
                    )

        graph_service.sync_from_db(db)
        return mem
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

# --- Ingestion & Extraction ---
@app.post("/api/v1/imports/conversations")
def import_conversations(
    provider: str,
    payload: List[Dict[str, Any]],
    workspace_id: Optional[str] = None,
    provider_account_id: Optional[str] = None,
    project_id: Optional[str] = None,
    auto_extract: bool = True,
    db: Session = Depends(get_db)
):
    ws_id = workspace_id or "default-workspace"
    ws = db.query(Workspace).filter(Workspace.id == ws_id).first()
    if not ws:
        raise HTTPException(status_code=404, detail=f"Workspace '{ws_id}' not found")

    if project_id:
        proj = db.query(Project).filter(Project.id == project_id).first()
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")
        if proj.workspace_id != ws_id:
            raise HTTPException(status_code=400, detail="Project does not belong to specified workspace")

    if provider_account_id:
        pa = db.query(ProviderAccount).filter(ProviderAccount.id == provider_account_id).first()
        if not pa:
            raise HTTPException(status_code=404, detail=f"ProviderAccount '{provider_account_id}' not found")
        if pa.user_id != ws.user_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"ProviderAccount user_id '{pa.user_id}' does not match Workspace user_id '{ws.user_id}'"
            )

    normalized_convs = importer_registry.import_conversations(provider, payload)
    imported_ids = []
    total_extracted_memories = 0
    all_diffs = []

    for nc in normalized_convs:
        conv = Conversation(
            title=nc.title,
            provider_account_id=provider_account_id,
            external_id=nc.external_id,
            created_at=nc.created_at or datetime.now(timezone.utc),
            updated_at=nc.updated_at or datetime.now(timezone.utc),
            raw_metadata=nc.raw_metadata
        )
        db.add(conv)
        db.commit()
        db.refresh(conv)
        imported_ids.append(conv.id)

        db_messages = []
        for nm in nc.messages:
            msg = Message(
                conversation_id=conv.id,
                role=nm.role,
                content=nm.content,
                sequence_index=nm.sequence_index,
                external_id=nm.external_id,
                created_at=nm.created_at or datetime.now(timezone.utc),
                raw_metadata=nm.raw_metadata
            )
            db.add(msg)
            db_messages.append(msg)
        db.commit()

        if auto_extract:
            for msg in db_messages:
                actual_method = "hybrid_llm_rule" if hybrid_extractor.llm_extractor else "rule_heuristic"
                candidates = hybrid_extractor.extract(msg.role, msg.content, use_llm=True)
                if candidates:
                    existing_mems = db.query(Memory).filter(Memory.workspace_id == ws_id).all()
                    diffs = memory_manager.record_diff(existing_mems, candidates, workspace_id=ws_id, project_id=project_id)
                    all_diffs.extend([d.model_dump() for d in diffs])

                    for cand, diff in zip(candidates, diffs):
                        # If duplicate / unchanged, skip re-inserting
                        if diff.change_type == "UNCHANGED":
                            continue

                        # If candidate supersedes an existing active memory, we don't need to do it here,
                        # we can do it all in the post-creation block below to ensure atomic relationships.

                        cand_status = "review_required" if diff.review_required else cand.status

                        mem = Memory(
                            workspace_id=ws_id,
                            project_id=project_id,
                            source_message_id=msg.id,
                            source_conversation_id=conv.id,
                            memory_type=cand.memory_type,
                            statement=cand.statement,
                            rationale=cand.rationale,
                            structured_claim=cand.structured_claim,
                            details=cand.details,
                            status=cand_status,
                            confidence=cand.confidence,
                            extraction_method=actual_method
                        )
                        db.add(mem)
                        db.commit()
                        db.refresh(mem)

                        if diff.change_type == "SUPERSEDED" and diff.existing_memory_id:
                            mem.superseded_by_id = None  # this is the new one
                            old_mem = db.query(Memory).filter(Memory.id == diff.existing_memory_id).first()
                            if old_mem and old_mem.structured_claim:
                                subject = old_mem.structured_claim.get("subject")
                                predicate = old_mem.structured_claim.get("predicate")
                                obj = old_mem.structured_claim.get("object")

                                if subject and predicate and obj:
                                    all_active = db.query(Memory).filter(
                                        Memory.workspace_id == ws_id,
                                        Memory.status == "active"
                                    ).all()

                                    mems_to_supersede = []
                                    for act_mem in all_active:
                                        if act_mem.structured_claim and act_mem.structured_claim.get("subject") == subject and act_mem.structured_claim.get("predicate") == predicate and act_mem.structured_claim.get("object") == obj:
                                            if mem.project_id != act_mem.project_id:
                                                continue

                                            mem_scope = mem.structured_claim.get("scope") or {} if mem.structured_claim else {}
                                            act_scope = act_mem.structured_claim.get("scope") or {}

                                            # Helper to check scope distinction inline
                                            scopes_distinct = False
                                            for k in set(mem_scope.keys()).union(set(act_scope.keys())):
                                                v1 = mem_scope.get(k)
                                                v2 = act_scope.get(k)
                                                if v1 and v2 and v1 != v2:
                                                    scopes_distinct = True
                                                    break

                                            if scopes_distinct:
                                                continue

                                            mems_to_supersede.append(act_mem)

                                    for t_mem in mems_to_supersede:
                                        t_mem.superseded_by_id = mem.id
                                        t_mem.status = "superseded"
                                        t_mem.updated_at = datetime.now(timezone.utc)
                                        t_version = MemoryVersion(
                                            memory_id=t_mem.id,
                                            version_number=round(t_mem.version + 1.0, 1),
                                            statement=t_mem.statement,
                                            rationale=t_mem.rationale,
                                            structured_claim=t_mem.structured_claim,
                                            details=t_mem.details,
                                            status="superseded",
                                            change_reason=f"Superseded during conversation import by {mem.id}"
                                        )
                                        t_mem.version = t_version.version_number
                                        db.add(t_version)

                                        vector_store.upsert(
                                            t_mem.id,
                                            f"{t_mem.statement} {t_mem.rationale or ''}",
                                            {"workspace_id": t_mem.workspace_id, "project_id": t_mem.project_id, "status": "superseded"}
                                        )
                                        graph_service.add_edge(
                                            db=db,
                                            source_type="memory",
                                            source_id=mem.id,
                                            relation="SUPERSEDES",
                                            target_type="memory",
                                            target_id=t_mem.id,
                                            workspace_id=mem.workspace_id,
                                        )
                                    db.commit()

                        vector_store.upsert(
                            mem.id,
                            f"{mem.statement} {mem.rationale or ''}",
                            {"workspace_id": mem.workspace_id, "project_id": mem.project_id, "status": mem.status}
                        )
                        total_extracted_memories += 1

    graph_service.sync_from_db(db)

    return {
        "status": "success",
        "provider": provider,
        "imported_conversations": len(imported_ids),
        "extracted_memories": total_extracted_memories,
        "diffs_identified": len(all_diffs),
        "diffs": all_diffs[:10]
    }

# --- Hybrid Search ---
@app.get("/api/v1/search", response_model=List[SearchResultItem])
def search_memory(
    query: str,
    workspace_id: Optional[str] = None,
    project_id: Optional[str] = None,
    limit: int = 15,
    include_superseded: bool = False,
    db: Session = Depends(get_db)
):
    return retrieval_engine.search(
        db=db,
        query=query,
        workspace_id=workspace_id,
        project_id=project_id,
        limit=limit,
        include_superseded=include_superseded
    )

# --- Context Engine ---
@app.get("/api/v1/context", response_model=PortableContextPackage)
def get_context_package(
    query: str,
    workspace_id: Optional[str] = None,
    project_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    return context_engine.build_context(db=db, query=query, workspace_id=workspace_id, project_id=project_id)

# --- Knowledge Graph ---
@app.get("/api/v1/graph", response_model=GraphData)
def get_knowledge_graph(
    workspace_id: Optional[str] = None,
    center_node: Optional[str] = None,
    depth: int = 2,
    db: Session = Depends(get_db)
):
    request_graph = KnowledgeGraphService()
    request_graph.sync_from_db(db, workspace_id=workspace_id)
    return request_graph.get_subgraph(center_node=center_node, depth=depth)

# --- Provider Capabilities ---
@app.get("/api/v1/providers/capabilities")
def get_provider_capabilities():
    return provider_registry.list_all_capabilities()

# --- Export & Import ---
@app.get("/api/v1/exports/canonical")
def export_canonical_memory(
    workspace_id: Optional[str] = None,
    db: Session = Depends(get_db)
):
    return canonical_export_engine.export_all(db, workspace_id=workspace_id)

@app.post("/api/v1/imports/canonical")
def import_canonical_memory(payload: Dict[str, Any], db: Session = Depends(get_db)):
    counts = canonical_export_engine.import_all(db, payload)
    graph_service.sync_from_db(db)
    vector_store.rebuild_from_db(db)
    return {"status": "success", "imported_counts": counts}

# --- Dashboard Stats ---
@app.get("/api/v1/dashboard/stats")
def get_dashboard_stats(workspace_id: Optional[str] = None, db: Session = Depends(get_db)):
    mem_q = db.query(Memory).filter(Memory.status != "forgotten")
    proj_q = db.query(Project).filter(Project.status == "active")
    conv_q = db.query(Conversation)
    rev_q = db.query(Memory).filter(Memory.status == "review_required")

    if workspace_id:
        mem_q = mem_q.filter(Memory.workspace_id == workspace_id)
        proj_q = proj_q.filter(Project.workspace_id == workspace_id)
        rev_q = rev_q.filter(Memory.workspace_id == workspace_id)

    total_memories = mem_q.count()
    active_projects = proj_q.count()
    total_conversations = conv_q.count()
    pending_reviews = rev_q.count()

    # Count genuinely stale memories (age/stale_after/expired validity) once per memory,
    # separate from pending `review_required` items. Excludes forgotten/superseded items.
    from smriti.temporal import assess_freshness
    now_utc = datetime.now(timezone.utc)
    candidate_mems = mem_q.filter(Memory.status != "superseded").all()
    stale_memories = sum(1 for m in candidate_mems if assess_freshness(m, now=now_utc).is_stale)
    accounts = db.query(ProviderAccount).count()

    recent_mems = mem_q.order_by(Memory.updated_at.desc()).limit(5).all()

    return {
        "total_memories": total_memories,
        "active_projects": active_projects,
        "total_conversations": total_conversations,
        "pending_reviews": pending_reviews,
        "stale_memories": stale_memories,
        "provider_accounts": accounts,
        "recent_memories": [
            {
                "id": m.id,
                "statement": m.statement,
                "type": m.memory_type,
                "status": m.status,
                "confidence": m.confidence,
                "created_at": m.created_at.isoformat()
            }
            for m in recent_mems
        ]
    }
