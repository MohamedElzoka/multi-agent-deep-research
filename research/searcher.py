"""Search agent.

One agent run handles exactly one search task: search, fetch the most useful
pages, and return a few findings that point at the sources they came from. The
same class is instantiated once per task by the orchestrator, which is what
makes the searches run concurrently.

With a model configured the findings are written by the model, restricted to
the sources it was given. Without one they are quoted extracts from those pages.
Either way a finding always carries the URL it came from.
"""

from __future__ import annotations

import asyncio
import re
import time

from .models import SearchTask, Source, TaskResult
from .search import SearchClient, SearchError, domain_of
from .tracing import Tracer

SYSTEM = (
    "You are a search agent in a research pipeline. You get the snippets and page extracts collected for "
    "one search task. Return 2 to 4 findings as JSON only: {\"findings\": [{\"text\": \"...\", \"source\": "
    "\"<url copied from the input>\"}]}. Every finding must be supported by the given text and must reuse a "
    "URL from the input. Never add a source that is not in the input. If the text does not answer the task, "
    "return an empty findings list."
)


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{4,}", text.lower())}


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip('"“”\' ')


def _best_sentence(text: str, query: str, max_len: int = 260) -> str:
    """Pick the sentence that overlaps the query most, as a quoted extract."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 60]
    sentences = [s for s in sentences if len(s.split()) >= 6]
    if not sentences:
        return _clean(text)[:max_len]
    wanted = _terms(query)
    scored = sorted(sentences, key=lambda s: len(_terms(s) & wanted), reverse=True)
    best = _clean(scored[0])
    if len(best) > max_len:
        cut = best[:max_len].rsplit(" ", 1)[0]
        best = cut.rstrip(",;:") + "..."
    return best


class SearchAgent:
    def __init__(self, client: SearchClient, llm, tracer: Tracer, config):
        self.client = client
        self.llm = llm
        self.tracer = tracer
        self.config = config

    async def run(self, task: SearchTask) -> TaskResult:
        actor = f"search_agent:{task.id}"
        started = time.perf_counter()
        record = self.tracer.log(
            "search", "search_agent.start", actor=actor, data={"task_id": task.id, "query": task.question}
        )
        result = TaskResult(task_id=task.id, started_at=started)

        raw = await self._search(task, actor, result, record["seq"])
        if raw is None:
            result.status = "failed"
            result.ended_at = time.perf_counter()
            self.tracer.log(
                "search",
                "search_agent",
                actor=actor,
                status="error",
                data={"task_id": task.id, "query": task.question, "error": result.error, "attempts": result.attempts},
                duration_ms=(result.ended_at - started) * 1000,
                parent=record["seq"],
            )
            return result

        result.sources = [
            Source(
                id="",
                title=item.get("title", "").strip() or item["url"],
                url=item["url"],
                domain=domain_of(item["url"]),
                snippet=item.get("snippet", "")[:600],
            )
            for item in raw[: self.config.results_per_task]
        ]

        await self._fetch_pages(task, actor, result, record["seq"])
        result.findings = await self._findings(task, actor, result, record["seq"])

        fetched = [s for s in result.sources if s.fetch_status == "ok"]
        if not result.findings:
            result.status = "partial" if result.sources else "failed"
            result.error = result.error or "no findings could be extracted"
        elif len(fetched) < len(result.sources[: self.config.pages_per_task]):
            result.status = "partial"
        else:
            result.status = "ok"

        result.ended_at = time.perf_counter()
        self.tracer.log(
            "search",
            "search_agent",
            actor=actor,
            status="ok" if result.status == "ok" else ("error" if result.status == "failed" else "partial"),
            data={
                "task_id": task.id,
                "query": task.question,
                "sources": len(result.sources),
                "findings": len(result.findings),
                "fetch_failures": len([s for s in result.sources if s.fetch_status == "failed"]),
                "attempts": result.attempts,
                "result_status": result.status,
            },
            duration_ms=(result.ended_at - started) * 1000,
            parent=record["seq"],
        )
        return result

    # ------------------------------------------------------------------ steps
    async def _search(self, task: SearchTask, actor: str, result: TaskResult, parent: int):
        for attempt in range(1, self.config.search_retries + 2):
            result.attempts = attempt
            call_started = time.perf_counter()
            try:
                raw = await self.client.search(task.question, limit=self.config.results_per_task)
            except Exception as exc:
                latency = (time.perf_counter() - call_started) * 1000
                error = f"{type(exc).__name__}: {exc}"
                self.tracer.tool(
                    "search",
                    actor,
                    "web_search",
                    {"query": task.question, "backends": self.client.backends, "attempt": attempt},
                    latency_ms=latency,
                    status="error",
                    error=error,
                    parent=parent,
                )
                result.error = error
                if attempt <= self.config.search_retries:
                    self.tracer.log(
                        "search",
                        "search_agent.retry",
                        actor=actor,
                        status="partial",
                        data={"task_id": task.id, "attempt": attempt, "error": error},
                        parent=parent,
                    )
                    await asyncio.sleep(0.6 * attempt)
                    continue
                return None
            latency = (time.perf_counter() - call_started) * 1000
            engines = sorted({item.get("engine", "unknown") for item in raw})
            self.tracer.tool(
                "search",
                actor,
                "web_search",
                {"query": task.question, "backends": self.client.backends, "attempt": attempt},
                result={"count": len(raw), "served_by": engines, "urls": [item["url"] for item in raw[:5]]},
                latency_ms=latency,
                parent=parent,
            )
            result.error = ""
            return raw
        return None

    async def _fetch_pages(self, task: SearchTask, actor: str, result: TaskResult, parent: int) -> None:
        targets = result.sources[: self.config.pages_per_task]
        if not targets:
            return

        async def fetch(source: Source) -> None:
            call_started = time.perf_counter()
            try:
                title, text = await self.client.fetch_text(source.url)
            except Exception as exc:
                source.fetch_status = "failed"
                source.fetch_error = f"{type(exc).__name__}: {exc}"
                self.tracer.tool(
                    "search",
                    actor,
                    "fetch_page",
                    {"url": source.url},
                    latency_ms=(time.perf_counter() - call_started) * 1000,
                    status="error",
                    error=source.fetch_error,
                    parent=parent,
                )
                return
            source.fetch_status = "ok"
            source.excerpt = text
            if title and len(title) > len(source.title):
                source.title = title[:200]
            self.tracer.tool(
                "search",
                actor,
                "fetch_page",
                {"url": source.url},
                result={"chars": len(text), "title": source.title[:120]},
                latency_ms=(time.perf_counter() - call_started) * 1000,
                parent=parent,
            )

        await asyncio.gather(*(fetch(source) for source in targets))

    async def _findings(self, task: SearchTask, actor: str, result: TaskResult, parent: int) -> list[dict]:
        usable = [s for s in result.sources if s.fetch_status == "ok" and s.excerpt] or result.sources
        if not usable:
            return []

        if self.llm.available:
            bundle = []
            for source in usable:
                bundle.append(
                    {
                        "url": source.url,
                        "title": source.title,
                        "snippet": source.snippet,
                        "extract": source.excerpt[:1200],
                    }
                )
            user = (
                f"Search task: {task.question}\n\n"
                f"Collected text (JSON):\n{_json(bundle)}\n\n"
                "Return the findings as JSON."
            )
            try:
                raw = await self.llm.complete("search", actor, SYSTEM, user, max_tokens=600, parent=parent)
                findings = _parse_findings(raw, {s.url for s in usable})
                if findings:
                    return findings
                self.tracer.log(
                    "search",
                    "search_agent.fallback",
                    actor=actor,
                    status="partial",
                    data={"task_id": task.id, "reason": "model returned no usable findings"},
                    parent=parent,
                )
            except Exception as exc:
                self.tracer.log(
                    "search",
                    "search_agent.fallback",
                    actor=actor,
                    status="error",
                    data={"task_id": task.id, "error": f"{type(exc).__name__}: {exc}"},
                    parent=parent,
                )

        findings = []
        seen_text: set[str] = set()
        for source in usable[:4]:
            text = source.excerpt or source.snippet
            if not text:
                continue
            sentence = _best_sentence(text, task.question)
            key = sentence[:80].lower()
            if not sentence or key in seen_text:
                continue
            seen_text.add(key)
            findings.append({"text": sentence, "url": source.url})
        return findings[:3]


def _json(value) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)


def _parse_findings(raw: str, allowed_urls: set[str]) -> list[dict]:
    import json

    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?|```$", "", text).strip()
    data = json.loads(text)
    items = data.get("findings") if isinstance(data, dict) else data
    findings = []
    for item in items or []:
        finding_text = str(item.get("text", "")).strip()
        url = str(item.get("source", "")).strip()
        if finding_text and url in allowed_urls:
            findings.append({"text": finding_text[:600], "url": url})
    return findings[:4]


__all__ = ["SearchAgent", "SearchError"]
