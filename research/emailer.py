"""Email step.

Kept separate from the writer so delivery can be tested on its own and its real
status recorded. Three modes:

    draft      writes a real .eml file into the run directory, sends nothing
    simulated  records the intent only, sends nothing
    smtp       actually sends through SMTP_HOST

The returned status is what actually happened, never what was intended.
"""

from __future__ import annotations

import asyncio
import smtplib
import ssl
import time
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path

from .models import Delivery, Report, ResearchRequest
from .tracing import Tracer


def build_message(request: ResearchRequest, report: Report, config, run_id: str) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = f"Research report: {report.title[:120]}"
    message["From"] = config.report_from
    recipient = request.recipient or config.report_to or "unassigned@example.com"
    message["To"] = recipient
    message["Date"] = formatdate(localtime=True)
    message["Message-ID"] = make_msgid(domain="deep-research.local")
    message["X-Research-Run"] = run_id

    message.set_content(
        "Research report attached. The markdown body follows.\n\n" + report.markdown,
    )
    message.add_attachment(
        report.markdown.encode("utf-8"),
        maintype="text",
        subtype="markdown",
        filename=f"{run_id}-report.md",
    )
    return message


def _send_smtp(message: EmailMessage, config) -> str:
    """Blocking send. Returns the Message-ID the server accepted."""
    context = ssl.create_default_context()
    if config.smtp_port == 465:
        with smtplib.SMTP_SSL(config.smtp_host, config.smtp_port, context=context, timeout=30) as server:
            if config.smtp_user:
                server.login(config.smtp_user, config.smtp_password)
            server.send_message(message)
    else:
        with smtplib.SMTP(config.smtp_host, config.smtp_port, timeout=30) as server:
            if config.smtp_starttls:
                server.starttls(context=context)
            if config.smtp_user:
                server.login(config.smtp_user, config.smtp_password)
            server.send_message(message)
    return message["Message-ID"]


async def deliver(
    request: ResearchRequest,
    report: Report,
    config,
    tracer: Tracer,
    run_dir: Path,
    run_id: str,
) -> Delivery:
    record = tracer.log("deliver", "emailer.start", actor="emailer", data={"mode": config.email_mode})
    recipient = request.recipient or config.report_to
    delivery = Delivery(mode=config.email_mode, recipient=recipient)

    if config.email_mode == "simulated":
        delivery.status = "simulated"
        delivery.detail = "Simulated delivery only. No message was built and nothing was sent."
        return _finish(delivery, tracer, record["seq"])

    if config.email_mode == "smtp":
        if not config.smtp_host:
            delivery.status = "failed"
            delivery.detail = "EMAIL_MODE=smtp but SMTP_HOST is empty, so nothing was sent."
            return _finish(delivery, tracer, record["seq"])
        if not recipient:
            delivery.status = "failed"
            delivery.detail = "No recipient was given (form field or REPORT_TO), so nothing was sent."
            return _finish(delivery, tracer, record["seq"])
        message = build_message(request, report, config, run_id)
        started = time.perf_counter()
        try:
            message_id = await asyncio.to_thread(_send_smtp, message, config)
        except Exception as exc:
            delivery.status = "failed"
            delivery.detail = f"SMTP send failed: {type(exc).__name__}: {exc}"
            tracer.tool(
                "deliver",
                "emailer",
                "smtp_send",
                {"host": config.smtp_host, "port": config.smtp_port, "to": recipient},
                latency_ms=(time.perf_counter() - started) * 1000,
                status="error",
                error=delivery.detail,
                parent=record["seq"],
            )
            return _finish(delivery, tracer, record["seq"])
        delivery.status = "sent"
        delivery.message_id = message_id
        delivery.detail = f"Sent through {config.smtp_host}:{config.smtp_port} to {recipient}."
        tracer.tool(
            "deliver",
            "emailer",
            "smtp_send",
            {"host": config.smtp_host, "port": config.smtp_port, "to": recipient},
            result={"message_id": message_id},
            latency_ms=(time.perf_counter() - started) * 1000,
            parent=record["seq"],
        )
        copy_path = run_dir / f"{run_id}-sent.eml"
        copy_path.write_bytes(bytes(message))
        delivery.artifact_path = str(copy_path)
        return _finish(delivery, tracer, record["seq"])

    # Default: write a draft file. Nothing leaves the machine.
    message = build_message(request, report, config, run_id)
    draft_dir = run_dir / "outbox"
    draft_dir.mkdir(parents=True, exist_ok=True)
    draft_path = draft_dir / f"{run_id}-report.eml"
    draft_path.write_bytes(bytes(message))
    delivery.status = "draft"
    delivery.artifact_path = str(draft_path)
    delivery.detail = (
        f"Saved as a draft at {draft_path.name} in the run's outbox folder. Nothing was sent "
        "(EMAIL_MODE=draft)."
    )
    if not recipient:
        delivery.detail += " No recipient was set."
    tracer.tool(
        "deliver",
        "emailer",
        "write_draft",
        {"path": str(draft_path)},
        result={"bytes": draft_path.stat().st_size, "to": message["To"]},
        parent=record["seq"],
    )
    return _finish(delivery, tracer, record["seq"])


def _finish(delivery: Delivery, tracer: Tracer, parent: int) -> Delivery:
    tracer.log(
        "deliver",
        "delivery",
        actor="emailer",
        status="ok" if delivery.status in {"sent", "draft", "simulated"} else "error",
        data={
            "mode": delivery.mode,
            "status": delivery.status,
            "recipient": delivery.recipient,
            "detail": delivery.detail,
            "artifact_path": delivery.artifact_path,
            "message_id": delivery.message_id,
        },
        parent=parent,
    )
    return delivery
