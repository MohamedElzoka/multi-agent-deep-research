"""Planner agent.

Turns one research question into a small, bounded list of distinct search
tasks. It never searches and never writes the report: its whole job is the plan.

With a model configured it asks for JSON and validates the answer. Without one
it builds the plan from the question's structure: the entities being compared,
plus a fixed set of research angles, capped at MAX_SEARCH_TASKS.
"""

from __future__ import annotations

import json
import re

from .models import ResearchRequest, SearchTask
from .tracing import Tracer

SYSTEM = (
    "You are the planner in a research pipeline. You split one research question into a small set of "
    "focused, non-duplicative search tasks. Each task is a short web search query (under 20 words). "
    "Reply with JSON only: {\"tasks\": [{\"question\": \"...\", \"rationale\": \"...\"}]}. "
    "No commentary, no markdown fences."
)

# Angles used when no model is available. Each one is a short query modifier
# rather than a sentence, because search endpoints handle short queries better.
ANGLES = [
    ("", "establish what the question is about"),
    ("2026", "get the current state rather than the general background"),
    ("case study benchmark", "find documented results instead of opinion"),
    ("comparison alternatives", "put the options side by side"),
    ("limitations challenges", "surface what the evidence does not settle"),
]

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "for", "to", "in", "on", "is", "are", "was", "were", "what",
    "which", "how", "why", "does", "do", "did", "with", "by", "from", "that", "this", "it", "its",
    "best", "should", "can", "could", "would", "about", "into", "than", "then", "there", "their",
    "them", "they", "exist", "exists", "used", "using", "use", "between", "when", "where", "who",
    "differ", "difference", "differences", "compare", "compared", "comparison", "versus", "vs",
}

QUESTION_WORDS = re.compile(
    r"^(how|what|why|when|where|which|who|does|do|did|is|are|can|could|should|would|will)\b[\s,]*",
    re.I,
)


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def _key_terms(question: str) -> list[str]:
    words = [w for w in _normalise(question).split() if w not in STOPWORDS and len(w) > 2]
    seen, ordered = set(), []
    for word in words:
        if word not in seen:
            seen.add(word)
            ordered.append(word)
    return ordered


def _subject(question: str) -> str:
    """Drop the leading question words so the rest reads like a search phrase."""
    text = question.strip()
    while True:
        stripped = QUESTION_WORDS.sub("", text)
        if stripped == text:
            break
        text = stripped
    return text.strip(" ?.,")


ENTITY_STOP = {
    "differ", "differs", "compare", "compared", "work", "works", "handle", "handles", "help", "helps",
    "manage", "manages", "coordinate", "coordinates", "orchestrate", "orchestrates", "support",
    "supports", "for", "with", "in", "on", "to", "that", "which", "when", "how", "be", "is", "are",
    "and", "or", "used", "using",
}


def _trim_entity(text: str) -> str:
    """Keep the leading noun phrase of a clause, drop the verb and what follows."""
    words = []
    for word in text.split():
        if word.lower() in ENTITY_STOP:
            break
        words.append(word)
    return " ".join(words).strip(" ?.,")


def _entities(question: str) -> list[str]:
    """Split a comparison-style question into the things being compared."""
    subject = _subject(question)
    for pattern in (r"\s+(?:vs\.?|versus|compared (?:to|with)|or)\s+", r"\s+and\s+"):
        parts = re.split(pattern, subject, flags=re.I)
        if len(parts) == 2:
            first, second = (_trim_entity(part) for part in parts)
            if first and second and len(first.split()) <= 5 and len(second.split()) <= 5:
                return [first, second]
    return []


def rule_based_plan(request: ResearchRequest, max_tasks: int) -> list[SearchTask]:
    """Build the plan from the question itself, with no model involved."""
    question = request.question.strip()
    suffix_bits = [bit.strip() for bit in (request.scope, request.date_range) if bit.strip()]
    suffix = (" " + " ".join(suffix_bits)) if suffix_bits else ""

    tasks: list[SearchTask] = []
    entities = _entities(question)
    if entities:
        entity_words = {word for entity in entities for word in _normalise(entity).split()}
        shared = [term for term in _key_terms(question) if term not in entity_words][:4]
        for entity in entities[: max(1, max_tasks - 1)]:
            query = " ".join([entity] + shared).strip()
            tasks.append(
                SearchTask(
                    id=f"T{len(tasks) + 1}",
                    question=f"{query}{suffix}".strip(),
                    rationale=f"collect evidence about {entity} on its own",
                )
            )
        if len(tasks) < max_tasks:
            joined = " ".join(_key_terms(" ".join(entities))[:6] + shared[:3])
            tasks.append(
                SearchTask(
                    id=f"T{len(tasks) + 1}",
                    question=f"{joined} comparison{suffix}".strip(),
                    rationale="put the compared options side by side",
                )
            )
        return tasks

    terms = _key_terms(_subject(question))
    core = " ".join(terms[:6]) or _subject(question)
    for angle, rationale in ANGLES[:max_tasks]:
        query = f"{core} {angle}{suffix}".strip() if angle else f"{core}{suffix}".strip()
        tasks.append(SearchTask(id=f"T{len(tasks) + 1}", question=query, rationale=rationale))
    return tasks


def _parse_plan(raw: str, max_tasks: int) -> list[SearchTask]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?|```$", "", text).strip()
    data = json.loads(text)
    items = data.get("tasks") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError("planner returned no tasks")
    tasks: list[SearchTask] = []
    seen: set[str] = set()
    for item in items:
        question = str(item.get("question", "")).strip()
        key = _normalise(question)
        if not question or key in seen:
            continue
        seen.add(key)
        tasks.append(
            SearchTask(
                id=f"T{len(tasks) + 1}",
                question=question[:200],
                rationale=str(item.get("rationale", "")).strip()[:200],
            )
        )
        if len(tasks) >= max_tasks:
            break
    if not tasks:
        raise ValueError("planner returned only unusable tasks")
    return tasks


async def plan(request: ResearchRequest, llm, tracer: Tracer, config) -> dict:
    """Return {"tasks": [...], "strategy": "llm"|"rules", "note": "..."}."""
    record = tracer.log("plan", "planner.start", actor="planner", data={"question": request.question})
    context = [f"Question: {request.question}"]
    if request.scope:
        context.append(f"Scope: {request.scope}")
    if request.audience:
        context.append(f"Audience: {request.audience}")
    if request.date_range:
        context.append(f"Date range: {request.date_range}")
    context.append(f"Produce between 2 and {config.max_tasks} tasks.")

    if llm.available:
        try:
            raw = await llm.complete(
                "plan",
                "planner",
                SYSTEM,
                "\n".join(context),
                max_tokens=600,
                parent=record["seq"],
            )
            tasks = _parse_plan(raw, config.max_tasks)
            result = {"tasks": tasks, "strategy": "llm", "note": f"{len(tasks)} tasks from the model"}
        except Exception as exc:
            tracer.log(
                "plan",
                "planner.fallback",
                actor="planner",
                status="error",
                data={"error": f"{type(exc).__name__}: {exc}", "reason": "model plan unusable"},
                parent=record["seq"],
            )
            tasks = rule_based_plan(request, config.max_tasks)
            result = {"tasks": tasks, "strategy": "rules", "note": "rule-based plan after a model failure"}
    else:
        tasks = rule_based_plan(request, config.max_tasks)
        result = {"tasks": tasks, "strategy": "rules", "note": "rule-based plan (no model configured)"}

    tracer.log(
        "plan",
        "planner.plan",
        actor="planner",
        data={"strategy": result["strategy"], "tasks": [t.__dict__ for t in tasks]},
        parent=record["seq"],
    )
    return result
