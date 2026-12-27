"""Command-line runner.

    python run_cli.py "your research question"
    python run_cli.py "your question" --recipient someone@example.com --tasks 5

Useful for the sample run in this repository and for checking the pipeline
without opening the browser.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from research.config import Config
from research.models import ResearchRequest
from research.orchestrator import execute, new_run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multi-agent deep-research pipeline once.")
    parser.add_argument("question", help="the research question")
    parser.add_argument("--scope", default="", help="optional scope")
    parser.add_argument("--audience", default="", help="optional audience")
    parser.add_argument("--date-range", default="", help="optional date range")
    parser.add_argument("--recipient", default="", help="email the report should go to")
    parser.add_argument("--tasks", type=int, default=0, help="override MAX_SEARCH_TASKS")
    parser.add_argument("--run-id", default="", help="override the generated run id")
    args = parser.parse_args()

    overrides = {}
    if args.tasks:
        overrides["max_tasks"] = max(1, min(8, args.tasks))
    config = Config.from_env(**overrides)
    request = ResearchRequest(
        question=args.question,
        scope=args.scope,
        audience=args.audience,
        date_range=args.date_range,
        recipient=args.recipient,
    )
    result = asyncio.run(execute(request, config=config, run_id=args.run_id or new_run_id(request.question)))

    print(json.dumps({k: result[k] for k in ("run_id", "status", "plan", "evidence", "delivery")}, indent=2))
    print("\nreport:  ", result["files"]["report_md"])
    print("trace:   ", result["files"]["trace_html"])
    print("summary: ", json.dumps(result["summary"]["stages"]))
    print("cost:    ", result["summary"]["estimated_cost_usd"], "USD estimated")


if __name__ == "__main__":
    main()
