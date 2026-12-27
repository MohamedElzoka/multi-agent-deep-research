"""Data structures passed between the stages of a run.

The orchestrator owns the flow; each agent stage only reads and writes these
objects. Keeping them as plain dataclasses means the trace can serialise any
stage output without extra work.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def to_dict(obj: Any) -> Any:
    """Convert a dataclass (or a list of them) to plain JSON-ready data."""
    if isinstance(obj, list):
        return [to_dict(item) for item in obj]
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    return obj


@dataclass
class ResearchRequest:
    """What the user asked for, straight from the web form."""

    question: str
    scope: str = ""
    audience: str = ""
    date_range: str = ""
    recipient: str = ""
    run_id: str = ""


@dataclass
class SearchTask:
    """One focused search task produced by the planner."""

    id: str
    question: str
    rationale: str = ""


@dataclass
class Source:
    """A single web source, either as returned by search or after fetching."""

    id: str
    title: str
    url: str
    domain: str = ""
    snippet: str = ""
    excerpt: str = ""
    fetch_status: str = "not_fetched"  # ok | failed | skipped
    fetch_error: str = ""


@dataclass
class TaskResult:
    """What one search agent returned for its task."""

    task_id: str
    status: str = "ok"  # ok | partial | failed
    sources: list[Source] = field(default_factory=list)
    # Each finding is {"text": str, "url": str}; the evidence stage attaches source ids.
    findings: list[dict] = field(default_factory=list)
    attempts: int = 0
    error: str = ""
    started_at: float = 0.0
    ended_at: float = 0.0

    @property
    def duration_ms(self) -> float:
        if not self.started_at or not self.ended_at:
            return 0.0
        return round((self.ended_at - self.started_at) * 1000, 1)


@dataclass
class EvidenceBundle:
    """Everything the writer is allowed to use. Nothing else reaches it."""

    tasks: list[SearchTask] = field(default_factory=list)
    results: list[TaskResult] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    duplicates_removed: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


@dataclass
class Report:
    """The writer's output."""

    title: str
    markdown: str
    source_ids: list[str] = field(default_factory=list)


@dataclass
class Delivery:
    """The email step's real outcome. Never claim more than this shows."""

    mode: str = "draft"  # smtp | draft | simulated
    status: str = "draft"  # sent | draft | simulated | failed
    recipient: str = ""
    detail: str = ""
    artifact_path: str = ""
    message_id: str = ""
