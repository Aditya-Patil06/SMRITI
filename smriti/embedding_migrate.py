"""SMRITI Stage 3 — Operator-Invoked Embedding Migration & Reindexing Tool.

Supports safe, batched, resumable blue/green migration between embedding providers
and dimensions without overwriting or deleting existing active embeddings.

Design rules:
- Explicitly invoked by an operator (never auto-run at startup or during requests).
- Coexisting rows in `embedding_metadata` are keyed by
  `(memory_id, model_name, model_version, content_hash)`.
- Validates every embedding vector (dimension + finite real floats, rejects bool/NaN/Inf).
- Supports `--dry-run`, `--resume`, `--batch-size`, `--workspace-id`, and optional
  JSON checkpoint files for interruption recovery.
- Never silently deletes old embeddings or logs database credentials.
"""

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from smriti.config import normalize_database_url, settings
from smriti.embeddings import EmbeddingProvider, LocalEmbeddingProvider, MockEmbeddingProvider
from smriti.models import EmbeddingMetadata, Memory, build_engine_kwargs


@dataclass
class MigrationConfig:
    batch_size: int = 32
    workspace_id: Optional[str] = None
    dry_run: bool = False
    resume: bool = True
    checkpoint_path: Optional[str] = None

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")


@dataclass
class MigrationReport:
    model_name: str
    model_version: str
    dimension: int
    dry_run: bool
    total_eligible: int = 0
    skipped_existing: int = 0
    migrated: int = 0
    failed: int = 0
    batches_processed: int = 0
    failures: List[Dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _text_for_memory(mem: Memory) -> str:
    return f"{mem.statement} {mem.rationale or ''}"


def _validate_vector(vec: Any, expected_dim: int) -> List[float]:
    if not isinstance(vec, (list, tuple)):
        raise ValueError("Embedding output must be a sequence of floats.")
    if len(vec) != expected_dim:
        raise ValueError(f"Embedding dimension mismatch: expected {expected_dim}, got {len(vec)}.")
    cleaned: List[float] = []
    for elem in vec:
        if isinstance(elem, bool) or not isinstance(elem, (int, float)) or not math.isfinite(elem):
            raise ValueError(f"Embedding contains non-finite or non-numeric element: {elem!r}")
        cleaned.append(float(elem))
    return cleaned


def _load_checkpoint(path: Optional[str]) -> Set[str]:
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        return set()
    data = json.loads(p.read_text(encoding="utf-8"))
    completed = data.get("completed_ids", [])
    return set(completed) if isinstance(completed, list) else set()


def _save_checkpoint(path: Optional[str], completed_ids: Set[str], report: MigrationReport) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            {
                "model_name": report.model_name,
                "model_version": report.model_version,
                "dimension": report.dimension,
                "completed_ids": sorted(completed_ids),
                "failed": report.failed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp.replace(p)


def build_provider(provider_name: str, model_name: Optional[str] = None, dimension: Optional[int] = None) -> EmbeddingProvider:
    norm = (provider_name or "").strip().lower()
    if norm == "local":
        return LocalEmbeddingProvider(model_name=model_name or settings.embedding_model)
    if norm == "mock":
        return MockEmbeddingProvider(dimension=dimension or 128)
    raise ValueError(f"Unsupported embedding provider {provider_name!r}. Supported: local, mock.")


def run_embedding_migration(
    db: Session,
    provider: EmbeddingProvider,
    config: Optional[MigrationConfig] = None,
) -> MigrationReport:
    """Execute bounded, resumable, non-destructive embedding migration into `embedding_metadata`.

    Existing rows from previous models/versions are never modified or deleted.
    On per-item or batch error, only the failing record/batch is rolled back so
    previously committed batches and existing active embeddings remain intact.
    """
    cfg = config or MigrationConfig()
    dim = provider.dimension
    if not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"Invalid embedding provider dimension: {dim!r}")

    report = MigrationReport(
        model_name=provider.model_name,
        model_version=provider.model_version,
        dimension=dim,
        dry_run=cfg.dry_run,
    )

    q = db.query(Memory).filter(Memory.status != "forgotten").order_by(Memory.id.asc())
    if cfg.workspace_id:
        q = q.filter(Memory.workspace_id == cfg.workspace_id)
    eligible = q.all()
    report.total_eligible = len(eligible)

    checkpoint_done = _load_checkpoint(cfg.checkpoint_path) if cfg.resume else set()

    # Pre-fetch existing idempotency keys for the target model/version to prevent duplicates
    existing_rows = (
        db.query(EmbeddingMetadata.memory_id, EmbeddingMetadata.content_hash)
        .filter(
            EmbeddingMetadata.model_name == report.model_name,
            EmbeddingMetadata.model_version == report.model_version,
        )
        .all()
    )
    existing_keys = {(mid, chash) for mid, chash in existing_rows}

    pending: List[tuple[Memory, str, str]] = []
    for mem in eligible:
        txt = _text_for_memory(mem)
        chash = _content_hash(txt)
        if cfg.resume and ((mem.id, chash) in existing_keys or mem.id in checkpoint_done):
            report.skipped_existing += 1
            continue
        pending.append((mem, txt, chash))

    if cfg.dry_run or not pending:
        return report

    completed_ids = set(checkpoint_done)
    bind = db.get_bind() if hasattr(db, "get_bind") else None
    is_pg = bind is not None and bind.dialect.name == "postgresql"

    for start in range(0, len(pending), cfg.batch_size):
        batch = pending[start : start + cfg.batch_size]
        report.batches_processed += 1

        # Embed batch; on batch-level provider failure, fall back to per-item so healthy items proceed
        texts = [txt for _, txt, _ in batch]
        batch_vectors: List[Optional[List[float]]] = []
        batch_errors: List[Optional[str]] = []
        try:
            raw_vecs = provider.embed_batch(texts)
            if len(raw_vecs) != len(batch):
                raise ValueError(f"Batch output count mismatch: expected {len(batch)}, got {len(raw_vecs)}.")
            for rv in raw_vecs:
                batch_vectors.append(_validate_vector(rv, dim))
                batch_errors.append(None)
        except Exception as batch_exc:
            batch_vectors = []
            batch_errors = []
            for _mem, txt, _chash in batch:
                try:
                    batch_vectors.append(_validate_vector(provider.embed(txt), dim))
                    batch_errors.append(None)
                except Exception as item_exc:
                    batch_vectors.append(None)
                    batch_errors.append(str(item_exc) or type(batch_exc).__name__)

        batch_succeeded: List[str] = []
        try:
            for (mem, _txt, chash), vec, err in zip(batch, batch_vectors, batch_errors):
                if err is not None or vec is None:
                    report.failed += 1
                    report.failures.append({"memory_id": mem.id, "error": err or "embedding_failed"})
                    continue

                if (mem.id, chash) in existing_keys:
                    report.skipped_existing += 1
                    completed_ids.add(mem.id)
                    continue

                if is_pg:
                    from sqlalchemy.dialects.postgresql import insert as pg_insert
                    stmt = pg_insert(EmbeddingMetadata).values(
                        memory_id=mem.id,
                        model_name=report.model_name,
                        model_version=report.model_version,
                        embedding_dimension=dim,
                        content_hash=chash,
                        embedding=vec,
                    ).on_conflict_do_nothing(
                        index_elements=["memory_id", "model_name", "model_version", "content_hash"]
                    )
                    db.execute(stmt)
                else:
                    db.add(
                        EmbeddingMetadata(
                            memory_id=mem.id,
                            model_name=report.model_name,
                            model_version=report.model_version,
                            embedding_dimension=dim,
                            content_hash=chash,
                            embedding=vec,
                        )
                    )
                existing_keys.add((mem.id, chash))
                batch_succeeded.append(mem.id)

            db.commit()
            report.migrated += len(batch_succeeded)
            completed_ids.update(batch_succeeded)
            _save_checkpoint(cfg.checkpoint_path, completed_ids, report)
        except Exception as db_exc:
            db.rollback()
            for mid in batch_succeeded:
                report.failed += 1
                report.failures.append({"memory_id": mid, "error": f"db_commit_failed: {type(db_exc).__name__}"})

    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SMRITI operator-invoked embedding migration tool")
    parser.add_argument("--provider", required=True, choices=("local", "mock"), help="Target embedding provider")
    parser.add_argument("--model", default=None, help="Target model name (for local provider)")
    parser.add_argument("--dimension", type=int, default=None, help="Dimension override (mock provider only)")
    parser.add_argument("--batch-size", type=int, default=32, help="Memories per batch (default: 32)")
    parser.add_argument("--workspace-id", default=None, help="Optional workspace ID filter")
    parser.add_argument("--dry-run", action="store_true", help="Plan migration without writing embeddings")
    parser.add_argument("--no-resume", action="store_true", help="Do not skip checkpointed/existing rows")
    parser.add_argument("--checkpoint", default=None, help="Optional JSON checkpoint file path")
    parser.add_argument("--database-url", default=None, help="Override SMRITI_DATABASE_URL")
    args = parser.parse_args(argv)

    raw_url = args.database_url or settings.database_url
    norm_url = normalize_database_url(raw_url)
    eng = create_engine(norm_url, **build_engine_kwargs(norm_url, settings))
    Session = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    provider = build_provider(args.provider, model_name=args.model, dimension=args.dimension)
    cfg = MigrationConfig(
        batch_size=args.batch_size,
        workspace_id=args.workspace_id,
        dry_run=args.dry_run,
        resume=not args.no_resume,
        checkpoint_path=args.checkpoint,
    )

    try:
        with Session() as db:
            report = run_embedding_migration(db, provider, cfg)
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.failed == 0 else 1
    finally:
        eng.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
