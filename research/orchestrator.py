"""The orchestrator: plain application code that owns the run.

It decides the order of stages, launches the search agents concurrently, awaits
every one of them, hands the aggregated evidence to the writer, and then runs the
email step. No agent controls the flow.

`search_client` and `llm` can be passed in, which is what the tests use to run
the whole pipeline without a network or an API key.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime
from pathlib import Path

from .config import Config
from .emailer import deliver
from .evidence import aggregate
from .llm import LLMClient
from .models import ResearchRequest, TaskResult, to_dict
from .planner import plan
from .search import SearchClient
from .searcher import SearchAgent
from .tracing import Tracer
from .writer import write


def new_run_id(question: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:40].strip("-")
    return f"{stamp}-{slug or 'run'}"


class RunContext:
    """Writes status.json after every stage so the web page can poll it."""

    def __init__(self, run_id: str, request: ResearchRequest, run_dir: Path):
        self.run_id = run_id
        self.request = request
        self.run_dir = run_dir
        self.started = time.time()
        self.tasks: list[dict] = []

    def write_status(self, stage: str, status: str = "running", **extra) -> None:
        state = {
            "run_id": self.run_id,
            "question": self.request.question,
            "stage": stage,
            "status": status,
            "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
            "elapsed_s": round(time.time() - self.started, 1),
            "tasks": self.tasks,
            **extra,
        }
        (self.run_dir / "status.json").write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    def set_tasks(self, tasks) -> None:
        self.tasks = [
            {"id": task.id, "question": task.question, "rationale": task.rationale, "status": "queued"}
            for task in tasks
        ]

    def mark_task(self, task_id: str, status: str, **extra) -> None:
        for entry in self.tasks:
            if entry["id"] == task_id:
                entry.update({"status": status, **extra})


async def execute(
    request: ResearchRequest,
    config: Config | None = None,
    run_id: str | None = None,
    runs_dir: Path | None = None,
    search_client=None,
    llm=None,
) -> dict:
    """Run the whole pipeline once and return a summary plus the files it wrote."""
    config = config or Config.from_env()
    run_id = run_id or new_run_id(request.question)
    request.run_id = run_id
    runs_dir = Path(runs_dir or config.runs_dir)
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    tracer = Tracer(run_id, request, config.describe())
    ctx = RunContext(run_id, request, run_dir)
    (run_dir / "request.json").write_text(json.dumps(to_dict(request), indent=2, ensure_ascii=False), encoding="utf-8")
    tracer.log(
        "orchestrate",
        "run.start",
        actor="orchestrator",
        data={"question": request.question, "config": config.describe()},
    )
    ctx.write_status("planning")

    owned_client = None
    try:
        llm = llm or LLMClient(config, tracer)
        client = search_client
        if client is None:
            owned_client = SearchClient(config)
            client = await owned_client.__aenter__()
        result = await _pipeline(request, config, tracer, ctx, run_dir, run_id, client, llm)
        (run_dir / "run.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result
    except Exception as exc:
        tracer.log(
            "orchestrate",
            "run.error",
            actor="orchestrator",
            status="error",
            data={"error": f"{type(exc).__name__}: {exc}"},
        )
        tracer.finalize(error=f"{type(exc).__name__}: {exc}")
        tracer.write(run_dir)
        ctx.write_status("error", status="error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if owned_client is not None:
            await owned_client.__aexit__(None, None, None)


async def _pipeline(request, config, tracer, ctx, run_dir, run_id, client, llm) -> dict:
    plan_result = await plan(request, llm, tracer, config)
    tasks = plan_result["tasks"]
    ctx.set_tasks(tasks)
    (run_dir / "plan.json").write_text(
        json.dumps(
            {"strategy": plan_result["strategy"], "note": plan_result["note"], "tasks": to_dict(tasks)},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ctx.write_status("searching", plan_strategy=plan_result["strategy"])

    results = await _run_searches(tasks, client, llm, tracer, config, ctx)

    bundle = aggregate(tasks, results)
    (run_dir / "evidence.json").write_text(
        json.dumps(to_dict(bundle), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    tracer.log("aggregate", "orchestrator.evidence_ready", actor="orchestrator", data=bundle.stats)
    ctx.write_status("writing", evidence=bundle.stats)

    report = await write(request, bundle, llm, tracer, config)
    (run_dir / "report.md").write_text(report.markdown, encoding="utf-8")
    ctx.write_status("delivering", report_title=report.title)

    delivery = await deliver(request, report, config, tracer, run_dir, run_id)
    (run_dir / "delivery.json").write_text(json.dumps(to_dict(delivery), indent=2, ensure_ascii=False), encoding="utf-8")

    summary = tracer.finalize(
        plan={"strategy": plan_result["strategy"], "tasks": to_dict(tasks)},
        evidence_stats=bundle.stats,
        report_title=report.title,
        report_markdown=report.markdown,
        delivery=to_dict(delivery),
    )
    tracer.write(run_dir)
    result = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "status": "done",
        "plan": {"strategy": plan_result["strategy"], "tasks": to_dict(tasks)},
        "evidence": bundle.stats,
        "report": {"title": report.title, "path": str(run_dir / "report.md")},
        "delivery": to_dict(delivery),
        "summary": summary,
        "files": {
            "trace_html": str(run_dir / "trace.html"),
            "trace_json": str(run_dir / "trace.json"),
            "trace_jsonl": str(run_dir / "trace.jsonl"),
            "report_md": str(run_dir / "report.md"),
            "evidence_json": str(run_dir / "evidence.json"),
            "plan_json": str(run_dir / "plan.json"),
        },
    }
    ctx.write_status("done", status="done", summary=summary, delivery=to_dict(delivery))
    return result


async def _run_searches(tasks, client, llm, tracer, config, ctx) -> list[TaskResult]:
    """Launch every search agent at once, await all of them, keep task order."""

    async def tracked(task):
        agent = SearchAgent(client, llm, tracer, config)
        try:
            return task.id, await agent.run(task)
        except Exception as exc:  # one agent failing must not take the run down
            tracer.log(
                "search",
                "search_agent",
                actor=f"search_agent:{task.id}",
                status="error",
                data={"task_id": task.id, "error": f"{type(exc).__name__}: {exc}"},
            )
            return task.id, TaskResult(
                task_id=task.id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                started_at=time.time(),
                ended_at=time.time(),
            )

    futures = [asyncio.create_task(tracked(task)) for task in tasks]
    finished: dict[str, TaskResult] = {}
    for coro in asyncio.as_completed(futures):
        task_id, result = await coro
        finished[task_id] = result
        ctx.mark_task(
            task_id,
            result.status,
            sources=len(result.sources),
            findings=len(result.findings),
            duration_ms=result.duration_ms,
        )
        ctx.write_status("searching", completed=len(finished), total=len(tasks))
    return [finished[task.id] for task in tasks]
