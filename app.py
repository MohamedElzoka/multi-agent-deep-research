"""Web interface.

    python app.py            then open http://127.0.0.1:8000

The page posts a research question, then polls the run's status file while the
pipeline works, and finally shows the report, the delivery status and a link to
the trace. Nothing clever in the frontend on purpose: the trace and the report
are the deliverables, not the styling.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from research.config import ROOT, Config
from research.models import ResearchRequest
from research.orchestrator import execute, new_run_id

app = FastAPI(title="Multi-agent deep research", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")
templates = Jinja2Templates(directory=str(ROOT / "templates"))

_running: dict[str, asyncio.Task] = {}


def _config() -> Config:
    return Config.from_env()


def _run_dir(run_id: str) -> Path:
    return _config().runs_dir / run_id


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    config = _config()
    runs = []
    if config.runs_dir.exists():
        for status_path in sorted(config.runs_dir.glob("*/status.json"), reverse=True)[:10]:
            data = _read_json(status_path, {}) or {}
            runs.append(
                {
                    "run_id": data.get("run_id", status_path.parent.name),
                    "question": data.get("question", ""),
                    "stage": data.get("stage", ""),
                    "status": data.get("status", ""),
                    "started_at": data.get("started_at", ""),
                }
            )
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "request": request,
            "runs": runs,
            "config": config.describe(),
            "default_recipient": config.report_to,
        },
    )


@app.post("/research")
async def start_research(
    question: str = Form(...),
    scope: str = Form(""),
    audience: str = Form(""),
    date_range: str = Form(""),
    recipient: str = Form(""),
):
    config = _config()
    request = ResearchRequest(
        question=question.strip(),
        scope=scope.strip(),
        audience=audience.strip(),
        date_range=date_range.strip(),
        recipient=recipient.strip(),
    )
    run_id = new_run_id(request.question)
    task = asyncio.create_task(execute(request, config=config, run_id=run_id))
    _running[run_id] = task
    task.add_done_callback(lambda _: _running.pop(run_id, None))
    return RedirectResponse(url=f"/runs/{run_id}", status_code=303)


@app.get("/runs/{run_id}", response_class=HTMLResponse)
async def run_page(request: Request, run_id: str):
    run_dir = _run_dir(run_id)
    if not (run_dir / "status.json").exists() and not (run_dir / "request.json").exists():
        return HTMLResponse("<p>No such run.</p>", status_code=404)
    request_data = _read_json(run_dir / "request.json", {}) or {}
    return templates.TemplateResponse(
        request=request,
        name="run.html",
        context={"request": request, "run_id": run_id, "question": request_data.get("question", "")},
    )


@app.get("/api/runs/{run_id}")
async def run_status(run_id: str):
    run_dir = _run_dir(run_id)
    status = _read_json(run_dir / "status.json", {}) or {"run_id": run_id, "stage": "starting", "status": "running"}
    report_path = run_dir / "report.md"
    if report_path.exists():
        status["report_markdown"] = report_path.read_text(encoding="utf-8")
    delivery = _read_json(run_dir / "delivery.json")
    if delivery:
        status["delivery"] = delivery
    evidence = _read_json(run_dir / "evidence.json")
    if evidence:
        status["evidence_stats"] = evidence.get("stats", {})
    summary = _read_json(run_dir / "trace.json", {}).get("summary") if (run_dir / "trace.json").exists() else None
    if summary:
        status["summary"] = summary
    return JSONResponse(status)


@app.get("/runs/{run_id}/report", response_class=PlainTextResponse)
async def run_report(run_id: str):
    path = _run_dir(run_id) / "report.md"
    if not path.exists():
        return PlainTextResponse("Report not written yet.", status_code=404)
    return PlainTextResponse(path.read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/trace", response_class=HTMLResponse)
async def run_trace(run_id: str):
    path = _run_dir(run_id) / "trace.html"
    if not path.exists():
        return HTMLResponse("<p>Trace not written yet.</p>", status_code=404)
    return HTMLResponse(path.read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/evidence", response_class=JSONResponse)
async def run_evidence(run_id: str):
    path = _run_dir(run_id) / "evidence.json"
    if not path.exists():
        return JSONResponse({"error": "not written yet"}, status_code=404)
    return JSONResponse(_read_json(path, {}))


if __name__ == "__main__":
    import uvicorn

    cfg = _config()
    uvicorn.run("app:app", host=cfg.host, port=cfg.port, reload=False)
