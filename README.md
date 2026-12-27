# Multi-agent deep research

A small research application: you type a question, a planner breaks it into search
tasks, the tasks run in parallel, the evidence is collected and de-duplicated, a
writer turns it into a report with source links, and an email step delivers it.
The whole run is recorded in one trace.

This is the practice task for the mentorship course, Week 8 (Agent Frameworks and
Orchestration), built from the "Multi-Agent Deep-Research Application" lab
deliverable.

## What it does

1. Accepts a question in a web form (question, optional scope, audience, date range, recipient).
2. The planner agent turns it into a small list of distinct search tasks.
3. Each search task is handled by its own search agent, all of them started at the same time with `asyncio`, and every one is awaited.
4. Application code collects the results, removes duplicate URLs, keeps the source details and records what failed.
5. The writer agent writes the report from that evidence only, with source links, and says where the evidence is thin.
6. The email step builds the message and reports what actually happened: sent, draft, simulated or failed.
7. Every stage, agent call, tool call, retry and error is written to one trace (JSON, JSONL and a self-contained HTML page).

The application code is the orchestrator. Agents have one job each and never
control the flow.

## Quick start

```bash
git clone https://github.com/MohamedElzoka/multi-agent-deep-research.git
cd multi-agent-deep-research
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # optional, defaults work
python app.py
```

Open http://127.0.0.1:8000, type a question, press Start research. The page polls
the run while it works, then shows the report, the delivery status and a link to
the trace.

Run it without the browser instead:

```bash
python run_cli.py "How do LangGraph and CrewAI differ for orchestrating multi-agent systems?"
```

## Configuration

Everything is read from the environment or a `.env` file. Nothing is required:
the defaults run the whole pipeline with no API key.

| Variable | Default | What it does |
| --- | --- | --- |
| `LLM_PROVIDER` | `openai` if a key is set, else `offline` | `openai` uses the model, `offline` uses the rule-based agents |
| `OPENAI_API_KEY` | empty | key for the model |
| `LLM_MODEL` | `gpt-4o-mini` | model name |
| `SEARCH_BACKEND` | `tavily,bing,wikipedia` with a Tavily key, else `bing,wikipedia` | comma-separated backend chain |
| `TAVILY_API_KEY` | empty | Tavily search key, the most reliable backend |
| `MAX_SEARCH_TASKS` | 4 | cap on the planner's output |
| `RESULTS_PER_TASK` | 5 | results kept per search task |
| `PAGES_PER_TASK` | 3 | pages fetched and read per search task |
| `EMAIL_MODE` | `draft` | `draft`, `simulated` or `smtp` |
| `REPORT_TO`, `REPORT_FROM` | empty, `research-agent@example.com` | default recipient and sender |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_STARTTLS` | empty, 587 | only used when `EMAIL_MODE=smtp` |
| `RUNS_DIR` | `./runs` | where run folders are written |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | web server |

## Two ways to run it

With `LLM_PROVIDER=openai` the planner, the search agents and the writer all call
the model, and every call is recorded in the trace with tokens and an estimated
cost.

With `LLM_PROVIDER=offline` (the default when no key is set) there is no model
call at all: the planner builds the plan from the question's structure, the search
agents quote the most relevant sentence from each page they fetched, and the
writer assembles the report from those extracts. The run is real, the searches
are real, the sources are real, but the report is a set of quoted extracts rather
than a synthesised narrative. The trace marks which mode ran, and the report's
Limitations section says so.

## The trace

Each run writes its own folder under `runs/`:

```
runs/<run-id>/
  request.json      what was asked
  status.json       live stage, used by the web page while the run works
  plan.json         the planner's output
  evidence.json     every source, every finding, duplicates removed, failures
  report.md         the report
  delivery.json     the email step's real status
  trace.json        events plus a summary
  trace.jsonl       the same events, one JSON object per line
  trace.html        the whole run on one page: open this
  outbox/           the draft .eml when EMAIL_MODE=draft
```

`trace.html` answers the review questions directly: the stages in order, a bar
chart of the search spans showing which searches overlapped, where the wall time
went, the token and cost totals, every tool call with its latency, and every
error and retry.

## Delivery status

The email step never claims more than it did.

- `sent`: the SMTP server accepted the message. The trace keeps the Message-ID and a copy of the sent message.
- `draft`: a real `.eml` file was written into the run's `outbox/` folder. Nothing was sent.
- `simulated`: nothing was built and nothing was sent.
- `failed`: the send was attempted and did not work; the error is in the trace.

The default is `draft`, so a fresh checkout cannot email anyone by accident.

## Sample run

`samples/sample-run/` holds one complete run: the question, the plan, the
evidence, the report, the trace and the draft email.

Question: "How do LangGraph and CrewAI differ for orchestrating multi-agent systems?"
Mode: no model (`LLM_PROVIDER=offline`), search backend chain `bing,wikipedia`, delivery `draft`.
Result: 3 search tasks, 9 unique sources, 5 duplicate results removed, report written, delivery status `draft`.

Screenshots of the interface and the trace are in `docs/screenshots/`.

## Tests

```bash
python -m pytest tests -q
```

No network and no API key: a fake search backend and the offline client drive the
real orchestrator. The tests cover concurrent searches, a failing search task
(the run finishes and the failure reaches the report), duplicate removal, the
three delivery statuses, and the trace's stage order.

## Layout

```
app.py                 web interface (FastAPI + Jinja)
run_cli.py             same pipeline from the command line
research/
  config.py            environment and defaults
  models.py            the objects passed between stages
  planner.py           planner agent
  searcher.py          search agent
  search.py            search backends, page fetching, relevance check
  evidence.py          aggregation, de-duplication, source ids
  writer.py            writer agent, citation check
  emailer.py           email step and its honest status
  tracing.py           events, summary, trace files
  orchestrator.py      the flow: plan, gather, aggregate, write, deliver
templates/, static/    the two pages
tests/                 pipeline tests
samples/sample-run/    one finished run
docs/                  design note and screenshots
```

## Design note

`docs/DESIGN.md` explains why the orchestration is in code, where the parallel
execution happens, and why each agent has one responsibility.

## Known limits

- The no-key search backends are best effort. Bing's public results page degrades for some queries and Wikipedia only covers encyclopedic ground; the chain detects useless results and moves on, and a task that finds nothing is recorded as a failure instead of being papered over. For dependable results set `TAVILY_API_KEY`.
- The offline writer quotes sources instead of synthesising them. Set `OPENAI_API_KEY` for a written report.
- Runs are kept on disk in `runs/`, one folder each. There is no database and no authentication, which is fine for a local lab app and not fine for a shared server.
