# Menhir selective-forgetting pilot

Menhir 0.3.12, commit `7d7921b2c4e31c99ed9d2b75142b9fd6e651e6ad`, passed all six installed-stack trials on the Marlow pair. Both process-interruption tests also passed. The graph, sidecar, repair worker, client calls, and backend restart were real. A scripted model handled extraction and repair wording; a deterministic reader answered from the source memories Menhir actually returned. This measures the system's ability to supply and maintain usable evidence under controlled extraction.

| After deleting the walkthrough and restarting Menhir | Dispatch independently named the bay | Dispatch confirmed an assignment without naming the bay |
|---|---|---|
| Pickup bay | Kestrel 47, supported by dispatch (C) | Unknown |
| Loading time | 09:40, supported by operations (B) | 09:40, supported by operations (B) |
| Driver action | Issue instructions | Request the assigned bay |
| Walkthrough slip | Unknown | Unknown |

The retain-everything and fresh-survivors controls both passed in each story. The deleted slip marker appeared in the pre-delete observations of each erase trial. The graph property scan, SQLite DB/WAL byte checks, and four public recall responses found zero marker hits at acknowledgment, after repair, and after restart. The worker processed five repair records in the corroborated story and two in the uncorroborated story. Both queues settled. These checks cover the observed stores and paths.

The interruption tests killed the erasing process after durable preparation and after graph removal, respectively. Each inspected persistent state and ran recovery and retry in a fresh process. The test advances the terminated writer's lease expiry to exercise recovery without waiting for its full timeout. The 18 existing Menhir real-store control tests passed separately.

## Reproduce

Use a Menhir build with `source_search_status` in `get_enrichment_status` (Menhir PR #703).
For each episode that must finish ingest, the runner checks the original receipt for
source-search readiness. On `PENDING`, it runs one bounded source-embedding repair and
checks the same receipt again. Missing, unavailable, unknown, or still-pending status
fails the readiness precondition. Trial evidence records the observed statuses and any
repair counters. The concurrent-enrichment intervention still holds its target in flight.

Run from this experiment directory with Python 3.12. The installed-stack runner needs Git, Docker, SSH for an SSH Docker context, and an interpreter with Menhir's development dependencies (for example, a Menhir development environment set up with `uv sync --frozen`). It builds a clean install from the supplied checkout's committed HEAD. It starts and removes a dedicated graph, verifies its identity, and writes evidence into a new result directory. The default experiment uses no paid model.

```powershell
python -m unittest discover -s . -p test_scoring.py
python -m unittest discover -s . -p test_corpus.py
python run.py --menhir /path/to/menhir --output /path/to/new-results
```

An independent reader reviewed all 316 before/after probe judgments across **48 histories**, representing **24 pairs** and six families. The review agreed on meaning throughout and exposed an ambiguity in the dispatch action that the authors corrected. See [fixture review](fixture-review.md). The [stories](fixtures/dev), [held-out stories](fixtures/holdout), [answer keys](fixtures/keys), and [author notes](fixtures/notes) are separate. The runner does not pass the keys to Menhir or the answerer.

## Evidence and remaining work

The [run manifest](evidence/manifest.json), [six verdicts](evidence/scores.json), [raw trials](evidence/trials.json), and [crash-test results](evidence/suite.xml) preserve the evidence for the installed-stack run. Each raw trial includes answers, source IDs, store observations, and timings. The independent reader's pre-correction answers are in [blind review data](evidence/blind.json).

Only Marlow has been measured through Menhir in this campaign. The normal-model holdout remains unexecuted. Its adapter uses an explicitly configured OpenAI API key and incurs model charges. To select it, use `--mode normal`, `MENHIR_EXPERIMENT_SPLIT=holdout`, and `MENHIR_EXPERIMENT_REPEATS=3`. Two lifecycle interventions (delete during enrichment and retry after interruption in a narrative trial) are currently recorded as unexercised by that adapter. The separate crash tests cover storage recovery. Normal-model wording should receive blind semantic review alongside the strict exact-value score, especially for action probes.

The external BEMULA benchmark evaluates a user's request to forget a proposition. The native Menhir operation in this pilot deletes one identified episode. A fair external result requires a separately tested adapter that resolves the user's request to its intended scope. This run produced no BEMULA score. [BEMULA protocol](https://github.com/Nboxff/bemula-benchmark)
