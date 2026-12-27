# Design note

Short version: the orchestration lives in application code, the searches run
concurrently, and each agent has one job.

## Why code orchestration

The lab asks for a workflow whose stages are visible and testable. Putting the
flow in code (`research/orchestrator.py`) gives three things an agent-driven
framework would hide:

- The order is explicit: plan, then gather, then aggregate, then write, then
  deliver. You can read the sequence in one function.
- Failures are ordinary exceptions. One search agent failing is caught, recorded
  and turned into a failed task; the run continues with the evidence it has.
- The trace is ours. Every stage boundary, tool call, retry and error is recorded
  where it happens, so the trace matches the code instead of being reconstructed
  afterwards.

The model is used where judgement is needed: splitting a question into tasks,
reading a page for its findings, and writing the report. It is not asked to
decide what runs next.

## Where the parallel execution happens

`orchestrator._run_searches` creates one `asyncio.Task` per search task and then
awaits them as they complete:

```python
futures = [asyncio.create_task(tracked(task)) for task in tasks]
for coro in asyncio.as_completed(futures):
    task_id, result = await coro
```

Each search agent also fetches its pages concurrently with `asyncio.gather`, so a
task with three pages costs one round trip in wall time, not three.

`awaiting` matters: `as_completed` awaits every task, and the results are put
back into plan order before aggregation so the report is stable. The trace records
a start and end time for every search span, and the summary computes the pairwise
overlaps. In the sample run the three searches take 955 ms of work inside a
374 ms window, which is what the overlap section shows.

## Why these agents and no others

- **Planner**: turns a question into at most `MAX_SEARCH_TASKS` distinct queries.
  It does not search, so a bad plan shows up as bad queries rather than as a bad
  report.
- **Search agent**: one task in, a few findings with URLs out. It never sees the
  whole question, so it cannot wander off. The same definition is instantiated
  once per task, which is what the lab means by reusing one agent.
- **Writer**: gets the evidence bundle and nothing else. It has no search tool, so
  it cannot invent a source without it being visible in the citation check.
- **Emailer**: separate from the writer so delivery can be tested and its status
  recorded honestly.

There is no "manager" agent and no agent that calls other agents. Adding one would
not add a responsibility, only a layer.

## Guardrails worth knowing about

- **Relevance check on scraped backends.** A scraped results page can answer with
  unrelated pages. Before a result set is accepted it must mention the query's
  terms; if it does not, the client moves to the next backend in the chain and the
  attempt is recorded. API backends (Tavily, Wikipedia) rank their own results and
  are taken as they come.
- **Bounded findings.** Search agents return 2 to 4 findings, each tied to a URL
  they were given. Findings without a URL from the bundle are dropped.
- **Citation check.** After the writer runs, every `[S#]` in the report is checked
  against the evidence bundle. Unknown ids are removed and listed in the trace
  under `writer.citation_check`.
- **De-duplication with a record.** Sources are keyed on host, path and query with
  tracking parameters stripped. Duplicates are dropped but counted, and the report
  says how many.
- **Honest delivery.** `draft` writes a real `.eml` and says nothing was sent.
  `smtp` records the Message-ID on success and the exception on failure. There is
  no path where the app says "sent" without a server accepting the message.

## Trade-offs

- No model means no synthesis. The offline writer quotes the best sentence per
  page, which is honest and readable but not a written report. That is a
  deliberate fallback so the app runs on a fresh machine with no key, and the
  trace and the report both say which mode produced it.
- No-key search is best effort. Tavily is the reliable path; the chain exists so
  the app still returns something real without a key.
- Runs live on disk as folders. Simple to inspect, no database to install, and
  easy to delete.
