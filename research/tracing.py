"""Run tracing.

Every stage, agent call, tool call, retry and error goes through one Tracer.
At the end of a run the tracer writes three files into the run directory:

    trace.jsonl  one JSON object per event, in order (easy to grep)
    trace.json   the same events plus a summary and the run metadata
    trace.html   a single self-contained page a reviewer can open

The summary is what makes the trace answerable: it shows the order of stages,
which searches overlapped in time, where the wall time and tokens went, and
whether anything failed.
"""

from __future__ import annotations

import html
import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import estimate_cost


def _now() -> float:
    return time.time()


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone().isoformat(timespec="seconds")


class Tracer:
    """Collects the events of one run. Safe to call from concurrent tasks."""

    def __init__(self, run_id: str, request: Any, config_desc: dict):
        self.run_id = run_id
        self.request = request
        self.config_desc = config_desc
        self.started_at = _now()
        self.ended_at: float | None = None
        self.events: list[dict] = []
        self.summary: dict = {}
        self.meta: dict = {}
        self._lock = threading.Lock()
        self._seq = 0

    # ---------------------------------------------------------------- events
    def _append(self, record: dict) -> dict:
        with self._lock:
            self._seq += 1
            record["seq"] = self._seq
            record["t_rel_ms"] = round((record["t"] - self.started_at) * 1000, 1)
            self.events.append(record)
        return record

    def log(
        self,
        stage: str,
        event: str,
        actor: str = "orchestrator",
        data: dict | None = None,
        duration_ms: float | None = None,
        status: str = "ok",
        parent: int | None = None,
    ) -> dict:
        return self._append(
            {
                "t": _now(),
                "stage": stage,
                "event": event,
                "actor": actor,
                "status": status,
                "duration_ms": round(duration_ms, 1) if duration_ms is not None else None,
                "parent": parent,
                "data": data or {},
            }
        )

    @contextmanager
    def span(self, stage: str, event: str, actor: str = "orchestrator", data: dict | None = None):
        """Time a block of work and record it even when it raises."""
        record = self.log(stage, event + ".start", actor=actor, data=data)
        started = _now()
        try:
            yield record
        except Exception as exc:  # recorded, then re-raised for the caller
            self.log(
                stage,
                event + ".error",
                actor=actor,
                data={"error": f"{type(exc).__name__}: {exc}"},
                duration_ms=(_now() - started) * 1000,
                status="error",
                parent=record["seq"],
            )
            raise
        else:
            self.log(
                stage,
                event,
                actor=actor,
                data=data,
                duration_ms=(_now() - started) * 1000,
                parent=record["seq"],
            )

    # ------------------------------------------------------------ agent calls
    def llm(
        self,
        stage: str,
        actor: str,
        model: str,
        prompt: str,
        response: str,
        usage: dict | None = None,
        latency_ms: float | None = None,
        parent: int | None = None,
        extra: dict | None = None,
    ) -> dict:
        usage = usage or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        data = {
            "model": model,
            "prompt": prompt,
            "response": response,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": estimate_cost(model, prompt_tokens, completion_tokens),
        }
        if extra:
            data.update(extra)
        return self.log(stage, "llm_call", actor=actor, data=data, duration_ms=latency_ms, parent=parent)

    def tool(
        self,
        stage: str,
        actor: str,
        tool: str,
        args: dict,
        result: Any = None,
        latency_ms: float | None = None,
        status: str = "ok",
        error: str = "",
        parent: int | None = None,
    ) -> dict:
        data = {"tool": tool, "args": args, "result": result}
        if error:
            data["error"] = error
        return self.log(stage, "tool_call", actor=actor, data=data, duration_ms=latency_ms, status=status, parent=parent)

    # ---------------------------------------------------------------- finish
    def finalize(self, **meta) -> dict:
        self.ended_at = _now()
        self.meta.update(meta)
        wall_ms = round((self.ended_at - self.started_at) * 1000, 1)

        stages: list[dict] = []
        for event in self.events:
            if event["stage"] not in [s["stage"] for s in stages]:
                stages.append({"stage": event["stage"], "first_ms": event["t_rel_ms"], "duration_ms": 0.0})
            entry = next(s for s in stages if s["stage"] == event["stage"])
            if event.get("duration_ms"):
                entry["duration_ms"] = round(entry["duration_ms"] + event["duration_ms"], 1)
            entry["last_ms"] = event["t_rel_ms"]

        llm_calls = [e for e in self.events if e["event"] == "llm_call"]
        tool_calls = [e for e in self.events if e["event"] == "tool_call"]
        errors = [e for e in self.events if e.get("status") == "error"]
        retries = [e for e in self.events if e["event"].endswith(".retry")]

        searches = []
        for event in self.events:
            if event["event"] == "search_agent" and event.get("duration_ms") is not None:
                searches.append(
                    {
                        "task_id": event["data"].get("task_id", ""),
                        "start_ms": event["t_rel_ms"] - event["duration_ms"],
                        "end_ms": event["t_rel_ms"],
                        "duration_ms": event["duration_ms"],
                        "status": event["status"],
                    }
                )
        overlaps = []
        for i, first in enumerate(searches):
            for second in searches[i + 1 :]:
                overlap = min(first["end_ms"], second["end_ms"]) - max(first["start_ms"], second["start_ms"])
                if overlap > 0:
                    overlaps.append(
                        {
                            "a": first["task_id"],
                            "b": second["task_id"],
                            "overlap_ms": round(overlap, 1),
                        }
                    )

        self.summary = {
            "wall_ms": wall_ms,
            "stages": stages,
            "llm_calls": len(llm_calls),
            "prompt_tokens": sum(e["data"].get("prompt_tokens", 0) for e in llm_calls),
            "completion_tokens": sum(e["data"].get("completion_tokens", 0) for e in llm_calls),
            "estimated_cost_usd": round(sum(e["data"].get("cost_usd", 0.0) for e in llm_calls), 6),
            "tool_calls": len(tool_calls),
            "tool_failures": len([e for e in tool_calls if e.get("status") != "ok"]),
            "errors": len(errors),
            "retries": len(retries),
            "searches": searches,
            "search_parallel_overlaps": overlaps,
            "search_wall_ms": round(
                (max((s["end_ms"] for s in searches), default=0) - min((s["start_ms"] for s in searches), default=0)),
                1,
            ),
            "search_sum_ms": round(sum(s["duration_ms"] for s in searches), 1),
        }
        return self.summary

    # ----------------------------------------------------------------- files
    def write(self, run_dir: Path) -> dict:
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": self.run_id,
            "started_at": _iso(self.started_at),
            "ended_at": _iso(self.ended_at or _now()),
            "request": self.request.__dict__ if hasattr(self.request, "__dict__") else self.request,
            "config": self.config_desc,
            "summary": self.summary,
            "meta": self.meta,
            "events": self.events,
        }
        (run_dir / "trace.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        with (run_dir / "trace.jsonl").open("w", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        (run_dir / "trace.html").write_text(self.render_html(payload), encoding="utf-8")
        return payload

    # ------------------------------------------------------------------ html
    def render_html(self, payload: dict | None = None) -> str:
        payload = payload or {
            "run_id": self.run_id,
            "started_at": _iso(self.started_at),
            "request": self.request.__dict__ if hasattr(self.request, "__dict__") else self.request,
            "config": self.config_desc,
            "summary": self.summary,
            "meta": self.meta,
            "events": self.events,
        }
        esc = html.escape
        summary = payload["summary"]
        request = payload["request"]
        meta = payload.get("meta", {})
        events = payload["events"]
        searches = summary.get("searches", [])
        window_start = min((s["start_ms"] for s in searches), default=0.0)
        window_end = max((s["end_ms"] for s in searches), default=1.0)
        window_span = max(window_end - window_start, 1.0)

        rows = []
        for event in events:
            data = event.get("data") or {}
            detail = json.dumps(data, indent=2, ensure_ascii=False) if data else ""
            status_class = "bad" if event.get("status") == "error" else "good"
            duration = f"{event['duration_ms']:.0f} ms" if event.get("duration_ms") is not None else ""
            rows.append(
                "<tr>"
                f"<td class='num'>{event['seq']}</td>"
                f"<td class='num'>{event['t_rel_ms']:.0f}</td>"
                f"<td>{esc(event['stage'])}</td>"
                f"<td class='{status_class}'>{esc(event['event'])}</td>"
                f"<td>{esc(event['actor'])}</td>"
                f"<td class='num'>{duration}</td>"
                f"<td>{('<details><summary>details</summary><pre>' + esc(detail) + '</pre></details>') if detail else ''}</td>"
                "</tr>"
            )

        bars = []
        for search in searches:
            left = (search["start_ms"] - window_start) / window_span * 100
            width = max(search["duration_ms"] / window_span * 100, 0.8)
            label = f"{search['task_id']} · {search['duration_ms']:.0f} ms"
            bars.append(
                f"<div class='bar-row'><span class='bar-label'>{esc(search['task_id'])}</span>"
                f"<span class='bar-track'><span class='bar{' bad' if search['status'] != 'ok' else ''}' "
                f"style='left:{left:.2f}%;width:{width:.2f}%' title='{esc(label)}'></span></span>"
                f"<span class='bar-ms'>{search['duration_ms']:.0f} ms</span></div>"
            )

        stage_rows = "".join(
            f"<tr><td>{esc(s['stage'])}</td><td class='num'>{s['first_ms']:.0f}</td>"
            f"<td class='num'>{s.get('last_ms', 0):.0f}</td><td class='num'>{s['duration_ms']:.0f}</td></tr>"
            for s in summary.get("stages", [])
        )

        overlap_text = ", ".join(
            f"{o['a']} ↔ {o['b']} ({o['overlap_ms']:.0f} ms)" for o in summary.get("search_parallel_overlaps", [])
        ) or "none"

        plan = meta.get("plan") or {}
        plan_lines = "".join(
            f"<li><b>{esc(task.get('id', ''))}</b> {esc(task.get('question', ''))}"
            f"<br><span class='muted'>{esc(task.get('rationale', ''))}</span></li>"
            for task in plan.get("tasks", [])
        )
        delivery = meta.get("delivery") or {}
        evidence_stats = meta.get("evidence_stats") or {}
        report_md = meta.get("report_markdown", "")

        return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Trace · {esc(payload['run_id'])}</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 28px 32px 60px; color: #1c2430; background: #f7f8fa; }}
  h1 {{ font-size: 21px; margin: 0 0 4px; }}
  h2 {{ font-size: 16px; margin: 30px 0 10px; border-bottom: 1px solid #dde1e6; padding-bottom: 6px; }}
  .muted {{ color: #6b7684; }}
  .cards {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 16px 0 4px; }}
  .card {{ background: #fff; border: 1px solid #e2e6eb; border-radius: 8px; padding: 10px 14px; min-width: 132px; }}
  .card b {{ display: block; font-size: 19px; font-weight: 600; }}
  .card span {{ font-size: 12px; color: #6b7684; text-transform: uppercase; letter-spacing: .04em; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; border: 1px solid #e2e6eb; border-radius: 8px; overflow: hidden; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #eef1f4; vertical-align: top; font-size: 13px; }}
  th {{ background: #f0f3f6; font-weight: 600; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; color: #4a5563; }}
  .good {{ color: #1f6f43; }}
  .bad {{ color: #a83232; font-weight: 600; }}
  pre {{ margin: 6px 0 0; padding: 10px; background: #f4f6f8; border-radius: 6px; font-size: 12px; overflow-x: auto; white-space: pre-wrap; word-break: break-word; }}
  details summary {{ cursor: pointer; color: #34506b; }}
  .bar-row {{ display: flex; align-items: center; gap: 10px; margin: 5px 0; }}
  .bar-label {{ width: 120px; font-size: 13px; color: #4a5563; }}
  .bar-track {{ position: relative; flex: 1; height: 16px; background: #eaeef2; border-radius: 4px; }}
  .bar {{ position: absolute; top: 0; height: 16px; background: #4b7bb5; border-radius: 4px; }}
  .bar.bad {{ background: #b5544b; }}
  .bar-ms {{ width: 80px; text-align: right; font-size: 12px; color: #6b7684; font-variant-numeric: tabular-nums; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  .panel {{ background: #fff; border: 1px solid #e2e6eb; border-radius: 8px; padding: 14px 16px; }}
  ul {{ margin: 8px 0; padding-left: 20px; }}
</style></head>
<body>
<h1>Run trace · {esc(payload['run_id'])}</h1>
<div class="muted">Started {esc(payload['started_at'])} · {esc(str(request.get('question', '')))}</div>

<div class="cards">
  <div class="card"><b>{summary.get('wall_ms', 0)/1000:.1f}s</b><span>wall time</span></div>
  <div class="card"><b>{summary.get('llm_calls', 0)}</b><span>agent calls</span></div>
  <div class="card"><b>{summary.get('prompt_tokens', 0) + summary.get('completion_tokens', 0)}</b><span>tokens</span></div>
  <div class="card"><b>${summary.get('estimated_cost_usd', 0):.4f}</b><span>est. cost</span></div>
  <div class="card"><b>{summary.get('tool_calls', 0)}</b><span>tool calls</span></div>
  <div class="card"><b>{summary.get('errors', 0)}</b><span>errors</span></div>
  <div class="card"><b>{summary.get('retries', 0)}</b><span>retries</span></div>
</div>

<h2>Stages in order</h2>
<table><thead><tr><th>stage</th><th>starts at (ms)</th><th>ends at (ms)</th><th>recorded work (ms)</th></tr></thead>
<tbody>{stage_rows}</tbody></table>

<h2>Parallel search window</h2>
<div class="muted">Sum of search durations {summary.get('search_sum_ms', 0):.0f} ms inside a {summary.get('search_wall_ms', 0):.0f} ms window.
Overlaps: {esc(overlap_text)}</div>
{bars and ''.join(bars) or '<p class="muted">No search spans recorded.</p>'}

<div class="grid">
  <div class="panel"><h2 style="margin-top:0">Planner output</h2><ul>{plan_lines or '<li class="muted">not recorded</li>'}</ul></div>
  <div class="panel"><h2 style="margin-top:0">Evidence bundle</h2>
    <ul>
      <li>tasks planned: {evidence_stats.get('tasks', 0)}</li>
      <li>tasks ok / partial / failed: {evidence_stats.get('ok', 0)} / {evidence_stats.get('partial', 0)} / {evidence_stats.get('failed', 0)}</li>
      <li>unique sources: {evidence_stats.get('sources', 0)}</li>
      <li>duplicates removed: {evidence_stats.get('duplicates', 0)}</li>
    </ul>
  </div>
</div>

<h2>Delivery</h2>
<div class="panel">
  <p><b>status:</b> {esc(str(delivery.get('status', 'unknown')))} &nbsp; <b>mode:</b> {esc(str(delivery.get('mode', 'unknown')))}</p>
  <p class="muted">{esc(str(delivery.get('detail', '')))}</p>
  <p class="muted">recipient: {esc(str(delivery.get('recipient', '')))} · artifact: {esc(str(delivery.get('artifact_path', '')))}</p>
</div>

<h2>Report the writer produced</h2>
<div class="panel"><pre>{esc(report_md)}</pre></div>

<h2>Every event</h2>
<table><thead><tr><th>#</th><th>t+ms</th><th>stage</th><th>event</th><th>actor</th><th>duration</th><th>data</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
</body></html>
"""
