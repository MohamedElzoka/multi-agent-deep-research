"""Tests for the pipeline.

    python -m pytest tests -q        (or: python -m unittest discover tests)

No network and no API key: a fake search client and an offline "no model" client
drive the real orchestrator, so the concurrency, deduplication, partial-failure
and delivery-status behaviour are all exercised end to end.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest

from research.config import Config
from research.emailer import deliver
from research.evidence import aggregate
from research.models import ResearchRequest, Report
from research.orchestrator import execute
from research.tracing import Tracer


class FakeLLM:
    available = False


class FakeSearchClient:
    """Deterministic search backend with optional failures and delays."""

    backend = "fake"
    backends = ["fake"]

    def __init__(self, results=None, delay=0.0, fail_queries=(), fail_fetch=()):
        self.results = results or {}
        self.delay = delay
        self.fail_queries = set(fail_queries)
        self.fail_fetch = set(fail_fetch)
        self.search_calls = 0

    async def search(self, query, limit):
        self.search_calls += 1
        await asyncio.sleep(self.delay)
        for needle in self.fail_queries:
            if needle in query:
                raise RuntimeError("backend exploded")
        return self.results.get(query, self.results.get("default", []))[:limit]

    async def fetch_text(self, url, limit=4000):
        await asyncio.sleep(0.01)
        if url in self.fail_fetch:
            raise RuntimeError("404 not found")
        return "Page title", (
            "This is a long enough paragraph about the topic so the extractor keeps it. "
            "It mentions the subject of the search task in a sentence that should be selected."
        )


def make_config(tmp_path: Path, **overrides) -> Config:
    config = Config.from_env(
        llm_provider="offline",
        search_backend="fake",
        max_tasks=3,
        results_per_task=3,
        pages_per_task=1,
        email_mode="draft",
        runs_dir=tmp_path,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


RESULTS = {
    "default": [
        {"title": "Source A", "url": "https://example.com/a", "snippet": "Snippet A about the topic"},
        {"title": "Source B", "url": "https://example.org/b", "snippet": "Snippet B about the topic"},
    ]
}


def run(request_question: str, config: Config, client: FakeSearchClient):
    request = ResearchRequest(question=request_question, recipient="reader@example.com")
    return asyncio.run(execute(request, config=config, search_client=client, llm=FakeLLM()))


def test_searches_run_concurrently(tmp_path):
    config = make_config(tmp_path)
    client = FakeSearchClient(results=RESULTS, delay=0.25)
    started = time.perf_counter()
    result = run("How do multi agent frameworks behave under load", config, client)
    elapsed = time.perf_counter() - started

    # Three tasks of at least 250 ms each: serial work would take 750 ms.
    assert elapsed < 0.7, f"searches did not overlap (took {elapsed:.2f}s)"
    assert client.search_calls == 3
    assert result["evidence"]["tasks"] == 3
    overlaps = result["summary"]["search_parallel_overlaps"]
    assert overlaps, "trace recorded no overlap between search spans"
    assert all(o["overlap_ms"] > 0 for o in overlaps)


def test_partial_failure_does_not_stop_the_run(tmp_path):
    config = make_config(tmp_path)
    client = FakeSearchClient(results=RESULTS, fail_queries=["case study"])
    result = run("How do multi agent frameworks behave under load", config, client)

    assert result["status"] == "done"
    status_data = json.loads((Path(result["run_dir"]) / "status.json").read_text())
    statuses = [t["status"] for t in status_data["tasks"]]
    assert len(statuses) == 3
    assert statuses.count("failed") == 1
    evidence = json.loads((Path(result["run_dir"]) / "evidence.json").read_text())
    failed = [f for f in evidence["failures"] if f["status"] == "failed"]
    assert failed, "the failed search task was not recorded as a failure"
    assert failed[0]["attempts"] == 2, "the retry was not attempted"
    report = (Path(result["run_dir"]) / "report.md").read_text()
    assert "Limitations" in report
    assert "returned no usable findings" in report


def test_duplicate_sources_are_removed(tmp_path):
    shared = [{"title": "Same page", "url": "https://example.com/same/", "snippet": "x" * 80}]
    client = FakeSearchClient(results={"default": shared})
    config = make_config(tmp_path)
    result = run("How do multi agent frameworks behave under load", config, client)
    evidence = json.loads((Path(result["run_dir"]) / "evidence.json").read_text())

    assert len(evidence["sources"]) == 1
    assert evidence["stats"]["duplicates"] == 2
    assert evidence["stats"]["sources"] == 1


def test_draft_delivery_is_reported_as_draft(tmp_path):
    config = make_config(tmp_path, email_mode="draft")
    client = FakeSearchClient(results=RESULTS)
    result = run("How do multi agent frameworks behave under load", config, client)

    delivery = result["delivery"]
    assert delivery["status"] == "draft"
    assert delivery["mode"] == "draft"
    artifact = Path(delivery["artifact_path"])
    assert artifact.exists() and artifact.suffix == ".eml"
    assert "Nothing was sent" in delivery["detail"]


def test_smtp_failure_is_reported_as_failed(tmp_path, monkeypatch):
    config = make_config(tmp_path, email_mode="smtp", smtp_host="smtp.invalid", smtp_user="bot")
    monkeypatch.setattr("research.emailer._send_smtp", lambda message, cfg: (_ for _ in ()).throw(RuntimeError("boom")))
    tracer = Tracer("run-test", ResearchRequest(question="q"), config.describe())
    report = Report(title="t", markdown="# t\n")
    delivery = asyncio.run(deliver(ResearchRequest(question="q", recipient="a@b.c"), report, config, tracer, tmp_path, "run-test"))

    assert delivery.status == "failed"
    assert "SMTP send failed" in delivery.detail
    assert delivery.message_id == ""


def test_simulated_delivery_creates_no_artifact(tmp_path):
    config = make_config(tmp_path, email_mode="simulated")
    tracer = Tracer("run-test", ResearchRequest(question="q"), config.describe())
    report = Report(title="t", markdown="# t\n")
    delivery = asyncio.run(
        deliver(ResearchRequest(question="q", recipient="a@b.c"), report, config, tracer, tmp_path, "run-test")
    )
    assert delivery.status == "simulated"
    assert delivery.artifact_path == ""


def test_trace_records_the_stages_in_order(tmp_path):
    config = make_config(tmp_path)
    client = FakeSearchClient(results=RESULTS)
    result = run("How do multi agent frameworks behave under load", config, client)
    trace = json.loads((Path(result["run_dir"]) / "trace.json").read_text())
    stages = [s["stage"] for s in trace["summary"]["stages"]]

    for stage in ("plan", "search", "aggregate", "write", "deliver"):
        assert stage in stages, f"{stage} missing from the trace"
    assert stages.index("plan") < stages.index("search") < stages.index("aggregate") < stages.index("write")
    assert trace["summary"]["tool_calls"] >= 3
    assert (Path(result["run_dir"]) / "trace.html").exists()
    assert (Path(result["run_dir"]) / "trace.jsonl").exists()
    assert trace["meta"]["delivery"]["status"] == "draft"


def test_evidence_aggregation_keeps_findings_pointing_at_their_source():
    from research.models import SearchTask, Source, TaskResult

    task = SearchTask(id="T1", question="q")
    source = Source(id="", title="t", url="https://example.com/x")
    result = TaskResult(task_id="T1", status="ok", sources=[source], findings=[{"text": "finding", "url": source.url}])
    bundle = aggregate([task], [result])
    assert bundle.sources[0].id == "S1"
    assert result.findings[0]["source_id"] == "S1"
    assert result.findings[0]["text"].endswith("[S1]")
