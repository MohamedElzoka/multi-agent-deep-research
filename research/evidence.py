"""Evidence aggregation.

Plain application code, not an agent: it collects what the search agents
returned, removes duplicate URLs while remembering that it did, gives every
remaining source a stable id, attaches those ids to the findings, and keeps a
record of what failed.
"""

from __future__ import annotations

from urllib.parse import urlparse

from .models import EvidenceBundle, SearchTask, Source, TaskResult

TRACKING_PREFIXES = ("utm_", "ref", "fbclid", "gclid", "mc_cid", "mc_eid", "igshid")


def normalize_url(url: str) -> str:
    """A comparison key that ignores scheme, www, trailing slash and tracking params."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return url.strip().lower()
    host = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/") or "/"
    params = [
        part
        for part in parsed.query.split("&")
        if part and not part.split("=")[0].lower().startswith(TRACKING_PREFIXES)
    ]
    query = "&".join(sorted(params))
    return f"{host}{path}" + (f"?{query}" if query else "")


def aggregate(tasks: list[SearchTask], results: list[TaskResult]) -> EvidenceBundle:
    bundle = EvidenceBundle(tasks=list(tasks), results=list(results))
    seen: dict[str, Source] = {}
    url_to_id: dict[str, str] = {}

    for result in results:
        for source in result.sources:
            key = normalize_url(source.url)
            if key in seen:
                bundle.duplicates_removed.append(
                    {
                        "url": source.url,
                        "kept_as": seen[key].id,
                        "found_in_task": result.task_id,
                        "already_from_task": seen[key].url,
                    }
                )
                url_to_id.setdefault(source.url, seen[key].id)
                continue
            source.id = f"S{len(bundle.sources) + 1}"
            seen[key] = source
            url_to_id[source.url] = source.id
            bundle.sources.append(source)

    # Attach source ids to findings so the writer can cite them.
    for result in results:
        for finding in result.findings:
            source_id = url_to_id.get(finding.get("url", ""))
            if source_id:
                finding["source_id"] = source_id
                finding["text"] = f"{finding['text']} [{source_id}]"
            else:
                finding["source_id"] = ""

    bundle.failures = [
        {"task_id": r.task_id, "status": r.status, "error": r.error, "attempts": r.attempts}
        for r in results
        if r.status != "ok"
    ]
    bundle.stats = {
        "tasks": len(tasks),
        "ok": len([r for r in results if r.status == "ok"]),
        "partial": len([r for r in results if r.status == "partial"]),
        "failed": len([r for r in results if r.status == "failed"]),
        "sources": len(bundle.sources),
        "duplicates": len(bundle.duplicates_removed),
        "findings": sum(len(r.findings) for r in results),
        "fetch_ok": len([s for s in bundle.sources if s.fetch_status == "ok"]),
        "fetch_failed": len([s for s in bundle.sources if s.fetch_status == "failed"]),
    }
    return bundle
