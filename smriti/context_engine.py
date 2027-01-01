from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session
from smriti.models import Project, Task, Memory, Message, Conversation
from smriti.schemas import PortableContextPackage
from smriti.retrieval import retrieval_engine
from smriti.temporal import assess_freshness
from smriti.vector_store import DEFAULT_CONFIDENCE

# Deterministic character-per-token approximation used for max_tokens_approx budgeting.
# This is an approximation (~4 characters/token) rather than an exact model-specific token count.
CHARS_PER_TOKEN_APPROX = 4


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _assemble_prompt_within_budget(
    header_lines: List[str],
    footer_lines: List[str],
    sections: List[tuple[str, List[str]]],
    max_tokens_approx: int,
) -> str:
    """Assemble formatted markdown prompt within an approximate character-based token budget.

    Sections are added in priority order (constraints -> decisions -> project overview ->
    active tasks -> supporting memories). Lines within each section are appended in order
    until the budget is reached. Never exceeds max_chars when max_tokens_approx > 0.
    """
    if max_tokens_approx <= 0:
        return ""

    max_chars = max_tokens_approx * CHARS_PER_TOKEN_APPROX
    header_text = "\n".join(header_lines)
    footer_text = "\n".join(footer_lines)

    # Reserve space for header (and footer when it comfortably fits)
    if len(header_text) >= max_chars:
        return header_text[:max_chars]

    reserve_footer = len(footer_text) + 2 if footer_text and (len(header_text) + len(footer_text) + 2 <= max_chars) else 0
    remaining = max_chars - len(header_text) - reserve_footer

    body_parts: List[str] = []
    for heading, item_lines in sections:
        if not item_lines:
            continue
        heading_block = f"\n{heading}"
        # Skip section if heading + at least one line (or truncated portion) won't fit
        first_line = item_lines[0]
        min_needed = len(heading_block) + 1 + len(first_line)
        if min_needed > remaining:
            # Allow a compact inclusion of first line only if heading + snippet fits meaningfully
            available_for_line = remaining - len(heading_block) - 1
            if available_for_line > 16:
                snippet = first_line[: available_for_line - 3].rstrip() + "..."
                part = f"{heading_block}\n{snippet}"
                body_parts.append(part)
                remaining -= len(part) + 1
            continue

        added_lines: List[str] = [heading_block]
        used = len(heading_block)
        for line in item_lines:
            needed = 1 + len(line)
            if used + needed > remaining:
                break
            added_lines.append(line)
            used += needed

        if len(added_lines) > 1:
            section_text = "\n".join(added_lines)
            body_parts.append(section_text)
            remaining -= len(section_text) + 1

    parts = [header_text]
    if body_parts:
        parts.append("\n".join(body_parts))
    if reserve_footer:
        parts.append(footer_text)

    assembled = "\n".join(parts)
    if len(assembled) > max_chars:
        return assembled[:max_chars]
    return assembled


class ContextEngine:
    """Generates portable, compact, provider-agnostic context packages."""

    def build_context(
        self,
        db: Session,
        query: str,
        project_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        max_tokens_approx: int = 1500,
        shared_index: Optional[Any] = None,
    ) -> PortableContextPackage:
        project = None
        if project_id:
            proj_q = db.query(Project).filter(Project.id == project_id)
            if workspace_id is not None:
                proj_q = proj_q.filter(Project.workspace_id == workspace_id)
            project = proj_q.first()

        # 1. Retrieve relevant memories via Hybrid Retrieval
        search_kwargs: Dict[str, Any] = {
            "db": db,
            "query": query,
            "project_id": project_id,
            "workspace_id": workspace_id,
            "limit": 10,
            "include_superseded": False,
        }
        if shared_index is not None:
            search_kwargs["shared_index"] = shared_index
        search_hits = retrieval_engine.search(**search_kwargs)

        # 2. Batch-hydrate Memory, Message, and Conversation records (avoids N+1 queries)
        hit_ids = [hit.id for hit in search_hits]
        shared_mem_ids = list(shared_index.memory_ids) if (shared_index is not None and shared_index.memory_ids) else []
        memories_by_id: Dict[str, Memory] = {}
        if hit_ids:
            from sqlalchemy import or_
            mem_q = db.query(Memory).filter(Memory.id.in_(hit_ids))
            if workspace_id is not None:
                owned_cond = (Memory.workspace_id == workspace_id) & (Memory.project_id == project_id) if project_id is not None else (Memory.workspace_id == workspace_id)
                if shared_mem_ids:
                    mem_q = mem_q.filter(or_(owned_cond, Memory.id.in_(shared_mem_ids)))
                else:
                    mem_q = mem_q.filter(owned_cond)
            elif project_id is not None:
                mem_q = mem_q.filter(Memory.project_id == project_id)
            for mem in mem_q.all():
                memories_by_id[mem.id] = mem

        source_msg_ids = _dedupe_preserve_order([
            memories_by_id[hid].source_message_id
            for hid in hit_ids
            if (
                hid in memories_by_id
                and memories_by_id[hid].source_message_id
                and not (shared_index is not None and memories_by_id[hid].workspace_id != workspace_id)
            )
        ])
        messages_by_id: Dict[str, Message] = {}
        if source_msg_ids:
            for msg in db.query(Message).filter(Message.id.in_(source_msg_ids)).all():
                messages_by_id[msg.id] = msg

        conv_ids = _dedupe_preserve_order([
            msg.conversation_id for msg in messages_by_id.values() if msg.conversation_id
        ])
        conversations_by_id: Dict[str, Conversation] = {}
        if conv_ids:
            for conv in db.query(Conversation).filter(Conversation.id.in_(conv_ids)).all():
                conversations_by_id[conv.id] = conv

        relevant_memories_data: List[Dict[str, Any]] = []
        decisions_data: List[Dict[str, Any]] = []
        constraints_list: List[str] = []
        sources_list: List[Dict[str, Any]] = []
        seen_sources = set()
        now_utc = datetime.now(timezone.utc)

        for hit in search_hits:
            mem = memories_by_id.get(hit.id)
            if not mem:
                continue

            conf = float(mem.confidence) if mem.confidence is not None else DEFAULT_CONFIDENCE
            shared_prov = shared_index.provenance_for(mem.id) if (shared_index is not None and mem.workspace_id != workspace_id) else None
            mem_dict = {
                "id": mem.id,
                "type": mem.memory_type,
                "statement": mem.statement,
                "rationale": mem.rationale,
                "confidence": conf,
                "status": mem.status,
                "freshness": assess_freshness(mem, now=now_utc).to_metadata_dict(),
            }
            if shared_prov is not None:
                mem_dict["is_shared"] = True
                mem_dict["share_id"] = shared_prov["share_id"]
                mem_dict["source_workspace_id"] = shared_prov["source_workspace_id"]
            relevant_memories_data.append(mem_dict)

            if mem.memory_type == "decision":
                decisions_data.append(mem_dict)
            elif mem.memory_type == "constraint":
                constraints_list.append(mem.statement)

            # Never expose private source message/conversation snippets across workspaces for shared memories
            if shared_prov is None and mem.source_message_id and mem.source_message_id not in seen_sources:
                seen_sources.add(mem.source_message_id)
                msg = messages_by_id.get(mem.source_message_id)
                if msg:
                    conv = conversations_by_id.get(msg.conversation_id)
                    sources_list.append({
                        "message_id": msg.id,
                        "conversation_id": msg.conversation_id,
                        "conversation_title": conv.title if conv else "Unknown Conversation",
                        "snippet": msg.content[:200]
                    })

        # 3. Extract Project Tasks and Metadata
        tasks_data: List[Dict[str, Any]] = []
        if project:
            active_tasks = (
                db.query(Task)
                .filter(
                    Task.project_id == project.id,
                    Task.status.in_(["todo", "in_progress", "blocked"]),
                )
                .all()
            )
            for t in active_tasks:
                tasks_data.append({
                    "id": t.id,
                    "title": t.title,
                    "status": t.status,
                    "priority": t.priority
                })
            if project.constraints and isinstance(project.constraints, list):
                constraints_list.extend(str(c) for c in project.constraints if c)

        deduped_constraints = _dedupe_preserve_order(constraints_list)

        # 4. Synthesize summary
        proj_name = project.name if project else "General Context"
        summary = f"Synthesized context for {proj_name} based on '{query}'."

        # 5. Assemble formatted prompt respecting approximate token budget (priority order)
        header_lines = [
            "# PROJECT SMRITI CONTEXT PACKAGE",
            f"**Project**: {proj_name}",
            f"**Query**: {query}",
        ]
        overview_lines: List[str] = []
        if project:
            if project.goal:
                overview_lines.append(f"- Goal: {project.goal}")
            if project.architecture_overview:
                overview_lines.append(f"- Architecture: {project.architecture_overview}")
            if project.tech_stack:
                overview_lines.append(f"- Tech Stack: {', '.join(project.tech_stack)}")

        constraint_lines = [f"- {c}" for c in deduped_constraints]
        decision_lines = [
            f"- {d['statement']}" + (f" (Rationale: {d['rationale']})" if d["rationale"] else "")
            for d in decisions_data
        ]
        task_lines = [
            f"- [{t['status'].upper()}] {t['title']} (Priority: {t['priority']})"
            for t in tasks_data
        ]
        supporting_lines = [
            f"- [{m['type'].upper()}] {m['statement']}"
            for m in relevant_memories_data
            if m["type"] not in ("decision", "constraint")
        ]

        sections = [
            ("## Active Constraints", constraint_lines),
            ("## Key Decisions & Architecture Choices", decision_lines),
            ("## Project Overview", overview_lines),
            ("## Active Tasks & Next Steps", task_lines),
            ("## Supporting Knowledge & Facts", supporting_lines),
        ]
        footer_lines = [
            "\n## Instructions for AI",
            "Use the verified project state, decisions, and constraints above to maintain exact continuity. Do not contradict established architectural decisions unless requested.",
        ]

        formatted_prompt = _assemble_prompt_within_budget(
            header_lines=header_lines,
            footer_lines=footer_lines,
            sections=sections,
            max_tokens_approx=max_tokens_approx,
        )

        return PortableContextPackage(
            project_id=project.id if project else None,
            project_name=proj_name,
            query=query,
            summary=summary,
            goal=project.goal if project else None,
            architecture=project.architecture_overview if project else None,
            tech_stack=project.tech_stack if project else [],
            decisions=decisions_data,
            constraints=deduped_constraints,
            tasks=tasks_data,
            relevant_memories=relevant_memories_data,
            sources=sources_list,
            formatted_prompt=formatted_prompt
        )


context_engine = ContextEngine()
