"""SMRITI Stage 3 — Non-Destructive Temporal Memory & Freshness Policy.

Pure, stateless, independently testable module providing:
- Per-`memory_type` configurable decay and staleness thresholds (`TemporalPolicy`).
- Deterministic UTC normalization across SQLite naive and PostgreSQL aware timestamps.
- `assess_freshness(memory, now, policy)` classifying memories into:
    fresh, aging, stale, expired_validity, superseded, unconfirmed.
- `temporal_decay_factor(memory, now, policy)` computing bounded exponential decay
  that never reaches zero and preserves >= 0.95 weight for long-lived decisions,
  constraints, and architecture memories by default.

No database writes, mutations, or automatic deletions are ever performed here.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional

FRESHNESS_STATES = (
    "fresh",
    "aging",
    "stale",
    "expired_validity",
    "superseded",
    "unconfirmed",
)
STALE_FRESHNESS_STATES = frozenset({"stale", "expired_validity"})


@dataclass(frozen=True)
class MemoryTypeTemporalRule:
    """Decay and freshness thresholds for a given `memory_type`."""

    half_life_days: float
    min_decay_floor: float
    aging_days: float
    stale_days: float

    def __post_init__(self) -> None:
        if self.half_life_days <= 0:
            raise ValueError("half_life_days must be > 0.")
        if not (0.0 < self.min_decay_floor <= 1.0):
            raise ValueError("min_decay_floor must be in (0.0, 1.0].")
        if self.aging_days < 0 or self.stale_days < self.aging_days:
            raise ValueError("Thresholds must satisfy 0 <= aging_days <= stale_days.")


def _default_rules() -> Dict[str, MemoryTypeTemporalRule]:
    long_lived = MemoryTypeTemporalRule(
        half_life_days=3650.0,   # ~10 years
        min_decay_floor=0.95,    # protects core architectural truth
        aging_days=365.0,
        stale_days=1095.0,       # ~3 years
    )
    moderate = MemoryTypeTemporalRule(
        half_life_days=180.0,
        min_decay_floor=0.75,
        aging_days=90.0,
        stale_days=180.0,
    )
    fast = MemoryTypeTemporalRule(
        half_life_days=45.0,
        min_decay_floor=0.60,
        aging_days=21.0,
        stale_days=60.0,
    )
    return {
        # Very slow decay (long-lived decisions/constraints/architecture)
        "constraint": long_lived,
        "decision": long_lived,
        "architecture": long_lived,
        # Moderate decay
        "fact": moderate,
        "solution": moderate,
        "technology": moderate,
        "concept": moderate,
        # Faster decay
        "status_change": fast,
        "task": fast,
        "problem": fast,
    }


DEFAULT_FALLBACK_RULE = MemoryTypeTemporalRule(
    half_life_days=180.0,
    min_decay_floor=0.75,
    aging_days=90.0,
    stale_days=180.0,
)


@dataclass(frozen=True)
class TemporalPolicy:
    """Configurable per-type temporal decay and freshness policy."""

    rules: Mapping[str, MemoryTypeTemporalRule] = field(default_factory=_default_rules)
    default_rule: MemoryTypeTemporalRule = DEFAULT_FALLBACK_RULE

    def rule_for(self, memory_type: Optional[str]) -> MemoryTypeTemporalRule:
        key = (memory_type or "").strip().lower()
        return self.rules.get(key, self.default_rule)


DEFAULT_TEMPORAL_POLICY = TemporalPolicy()


@dataclass(frozen=True)
class FreshnessAssessment:
    """Result of evaluating a memory's temporal freshness."""

    state: str
    age_days: Optional[float]
    last_confirmed_at: Optional[datetime]
    decay_factor: float
    is_stale: bool

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "age_days": round(self.age_days, 2) if self.age_days is not None else None,
            "last_confirmed_at": self.last_confirmed_at.isoformat() if self.last_confirmed_at is not None else None,
            "decay_factor": round(self.decay_factor, 6),
            "is_stale": self.is_stale,
        }


def ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Normalize naive datetimes (e.g., SQLite) as UTC and convert aware datetimes to UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_reference_timestamp(memory: Any) -> Optional[datetime]:
    """Return reference timestamp in documented fallback order:
    last_confirmed_at -> updated_at -> created_at -> None.
    """
    for attr in ("last_confirmed_at", "updated_at", "created_at"):
        ts = getattr(memory, attr, None)
        if ts is not None:
            return ensure_utc(ts)
    return None


def temporal_decay_factor(
    memory: Any,
    now: Optional[datetime] = None,
    policy: Optional[TemporalPolicy] = None,
) -> float:
    """Compute bounded exponential temporal decay factor in [min_decay_floor, 1.0].

    Never returns 0.0. Missing timestamps return the rule's `min_decay_floor`.
    Future reference timestamps are clamped to age_days=0.0 (factor=1.0).
    """
    active_policy = policy or DEFAULT_TEMPORAL_POLICY
    now_utc = ensure_utc(now) or datetime.now(timezone.utc)
    rule = active_policy.rule_for(getattr(memory, "memory_type", None))

    ref_ts = get_reference_timestamp(memory)
    if ref_ts is None:
        return rule.min_decay_floor

    age_days = max(0.0, (now_utc - ref_ts).total_seconds() / 86400.0)
    raw_decay = 0.5 ** (age_days / rule.half_life_days)
    return max(rule.min_decay_floor, min(1.0, raw_decay))


def assess_freshness(
    memory: Any,
    now: Optional[datetime] = None,
    policy: Optional[TemporalPolicy] = None,
) -> FreshnessAssessment:
    """Classify memory freshness without modifying or deleting the memory.

    Classification precedence:
    1. `superseded`: status == "superseded" or `superseded_by_id` is set.
    2. `expired_validity`: `valid_until` is set and `valid_until <= now`.
    3. `unconfirmed`: no reference timestamp exists, OR (`last_confirmed_at` is None
       and status == "review_required").
    4. `stale`: (`stale_after` is set and `stale_after <= now`) OR `age_days >= rule.stale_days`.
    5. `aging`: `age_days >= rule.aging_days`.
    6. `fresh`: otherwise.

    `is_stale` is True for `stale` and `expired_validity`.
    """
    active_policy = policy or DEFAULT_TEMPORAL_POLICY
    now_utc = ensure_utc(now) or datetime.now(timezone.utc)
    rule = active_policy.rule_for(getattr(memory, "memory_type", None))

    status = (getattr(memory, "status", None) or "").strip().lower()
    superseded_by_id = getattr(memory, "superseded_by_id", None)
    last_confirmed_at = ensure_utc(getattr(memory, "last_confirmed_at", None))
    valid_until = ensure_utc(getattr(memory, "valid_until", None))
    stale_after = ensure_utc(getattr(memory, "stale_after", None))
    ref_ts = get_reference_timestamp(memory)

    age_days: Optional[float] = None
    if ref_ts is not None:
        age_days = max(0.0, (now_utc - ref_ts).total_seconds() / 86400.0)

    decay = temporal_decay_factor(memory, now=now_utc, policy=active_policy)

    if status == "superseded" or superseded_by_id:
        state = "superseded"
    elif valid_until is not None and valid_until <= now_utc:
        state = "expired_validity"
    elif ref_ts is None or (last_confirmed_at is None and status == "review_required"):
        state = "unconfirmed"
    elif (stale_after is not None and stale_after <= now_utc) or (
        age_days is not None and age_days >= rule.stale_days
    ):
        state = "stale"
    elif age_days is not None and age_days >= rule.aging_days:
        state = "aging"
    else:
        state = "fresh"

    return FreshnessAssessment(
        state=state,
        age_days=age_days,
        last_confirmed_at=last_confirmed_at,
        decay_factor=decay,
        is_stale=state in STALE_FRESHNESS_STATES,
    )
