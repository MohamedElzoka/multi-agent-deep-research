"""Writer agent.

Turns the evidence bundle into the report. It is only ever given the bundle, so
it cannot reach the web on its own. Citations are checked after the fact: any
source id the report uses that is not in the bundle is reported in the trace and
removed from the text.
"""

from __future__ import annotations

import json
import re

from .models import EvidenceBundle, Report, ResearchRequest
from .tracing import Tracer

SYSTEM = (
    "You are the writer in a research pipeline. You write a report using only the evidence you are given. "
    "Rules: never invent facts, numbers or sources; cite the source id in square brackets after each claim "
    "that comes from a source, like [S2]; keep the report readable and specific; say plainly where the "
    "evidence is thin, missing or contradictory. Use markdown with these sections: a title, "
    "'## Summary', '## Findings', '## Evidence and sources', '## Limitations', '## Conclusion'."
)


def _evidence_payload(bundle: EvidenceBundle) -> dict:
    return {
        "question": None,
        "tasks": [
            {
                "id": task.id,
                "question": task.question,
                "findings": [
                    f["text"] for f in next((r.findings for r in bundle.results if r.task_id == task.id), [])
                ],
            }
            for task in bundle.tasks
        ],
        "sources": [
            {
                "id": source.id,
                "title": source.title,
                "url": source.url,
                "snippet": source.snippet[:300],
                "extract": source.excerpt[:900],
            }
            for source in bundle.sources
        ],
        "failures": bundle.failures,
    }


def _rule_based_report(request: ResearchRequest, bundle: EvidenceBundle, note: str) -> Report:
    question = request.question.strip()
    title = question.rstrip("?.") or "Research report"
    lines = [f"# {title}", ""]

    usable_tasks = [r for r in bundle.results if r.findings]
    failed_tasks = [r for r in bundle.results if not r.findings]
    summary = (
        f"This report answers the question \"{question}\" from {len(bundle.sources)} unique sources "
        f"collected by {len(bundle.tasks)} search tasks"
    )
    if bundle.duplicates_removed:
        summary += f", after removing {len(bundle.duplicates_removed)} duplicate result(s)"
    summary += ". Each finding below is an extract from the page it cites, so the wording is the source's, not a paraphrase."
    if failed_tasks:
        summary += f" {len(failed_tasks)} of the {len(bundle.tasks)} tasks returned nothing usable, so coverage is incomplete."
    lines += ["## Summary", "", summary, ""]

    lines += ["## Findings", ""]
    if not usable_tasks:
        lines += ["No usable evidence was collected, so there are no findings to report.", ""]
    cited_so_far: set[str] = set()
    for result in usable_tasks:
        task = next((t for t in bundle.tasks if t.id == result.task_id), None)
        heading = task.question if task else result.task_id
        fresh = [f for f in result.findings if f.get("source_id") not in cited_so_far]
        if not fresh:
            continue  # this task only found pages an earlier task already covers
        lines += [f"### {result.task_id} - {heading}", ""]
        for finding in fresh:
            source_id = finding.get("source_id", "")
            cited_so_far.add(source_id)
            lines.append(f"- \"{finding['text'].rsplit(' [', 1)[0].strip()}\" [{source_id}]")
        lines.append("")

    lines += ["## Evidence and sources", ""]
    for source in bundle.sources:
        state = "" if source.fetch_status == "ok" else f" (page not fetched: {source.fetch_status})"
        lines.append(f"- [{source.id}] {source.title} - <{source.url}>{state}")
    lines.append("")

    lines += ["## Limitations", ""]
    if failed_tasks:
        for result in failed_tasks:
            lines.append(f"- Task {result.task_id} returned no usable findings ({result.error or result.status}).")
    if bundle.stats.get("fetch_failed"):
        lines.append(
            f"- {bundle.stats['fetch_failed']} source page(s) could not be fetched, so those findings rest on the "
            "search snippet alone."
        )
    lines.append(f"- {note}")
    lines.append("- This report only covers what the search results exposed. It is not a systematic review.")
    lines.append("")

    lines += ["## Conclusion", ""]
    if usable_tasks:
        lines.append("The collected sources support the following, in their own words:")
        lines.append("")
        used_sources: set[str] = set()
        for result in usable_tasks:
            for finding in result.findings:
                source_id = finding.get("source_id", "")
                if not source_id or source_id in used_sources:
                    continue
                used_sources.add(source_id)
                text = finding["text"].rsplit(" [", 1)[0].strip()
                lines.append(f"- {text} [{source_id}]")
                break
        lines.append("")
        lines.append(
            "Where the sources are silent or disagree, this report does not settle the question. "
            "The limitations above list what is missing."
        )
    else:
        lines.append("The search did not return enough evidence to answer the question.")
    lines.append("")

    return Report(
        title=title,
        markdown="\n".join(lines),
        source_ids=[source.id for source in bundle.sources],
    )


def _check_citations(markdown: str, bundle: EvidenceBundle) -> tuple[str, list[str]]:
    known = {source.id for source in bundle.sources}
    cited = re.findall(r"\[(S\d+)\]", markdown)
    unknown = sorted({cid for cid in cited if cid not in known})
    for cid in unknown:
        markdown = markdown.replace(f"[{cid}]", "")
    return markdown, unknown


async def write(request: ResearchRequest, bundle: EvidenceBundle, llm, tracer: Tracer, config) -> Report:
    record = tracer.log(
        "write",
        "writer.start",
        actor="writer",
        data={"sources": len(bundle.sources), "findings": bundle.stats.get("findings", 0)},
    )

    if llm.available and bundle.sources:
        payload = _evidence_payload(bundle)
        payload["question"] = request.question
        user = (
            f"Research question: {request.question}\n"
            f"Scope: {request.scope or 'not specified'}\n"
            f"Audience: {request.audience or 'general'}\n"
            f"Date range: {request.date_range or 'not specified'}\n\n"
            f"Evidence (JSON):\n{json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            markdown = await llm.complete("write", "writer", SYSTEM, user, max_tokens=1800, parent=record["seq"])
            if markdown:
                markdown, unknown = _check_citations(markdown, bundle)
                tracer.log(
                    "write",
                    "writer.citation_check",
                    actor="writer",
                    status="partial" if unknown else "ok",
                    data={"cited": sorted(set(re.findall(r'\[(S\d+)\]', markdown))), "unknown_ids_removed": unknown},
                    parent=record["seq"],
                )
                title_match = re.search(r"^#\s+(.+)$", markdown, re.M)
                title = title_match.group(1).strip() if title_match else request.question.rstrip("?")
                report = Report(
                    title=title,
                    markdown=markdown,
                    source_ids=sorted(set(re.findall(r'\[(S\d+)\]', markdown))),
                )
                tracer.log(
                    "write",
                    "writer.report",
                    actor="writer",
                    data={"title": title, "chars": len(markdown), "strategy": "model"},
                    parent=record["seq"],
                )
                return report
            raise ValueError("empty report from the model")
        except Exception as exc:
            tracer.log(
                "write",
                "writer.fallback",
                actor="writer",
                status="error",
                data={"error": f"{type(exc).__name__}: {exc}", "reason": "model report unusable"},
                parent=record["seq"],
            )
            note = "The writer ran without a model: findings are quoted extracts, not a synthesised narrative."
    else:
        note = (
            "No language model was configured for this run (LLM_PROVIDER=offline), so the writer produced an "
            "extractive report instead of a synthesised one."
        )

    report = _rule_based_report(request, bundle, note)
    tracer.log(
        "write",
        "writer.report",
        actor="writer",
        data={"title": report.title, "chars": len(report.markdown), "strategy": "rules"},
        parent=record["seq"],
    )
    return report
