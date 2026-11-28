# Why the independent parade witness was missing

The missing source was C, receipt `e5e69d6c-32eb-4854-af23-94875a9252e7`. In the original erase-arm backend log, line 78 records “Source-memory episode embedding skipped” for that exact receipt with `TimeoutError` at 17:25:44.798. This occurred during ingestion, before deletion. The receipt ultimately reached READY. The installed Menhir 0.3.12 ingestion code applies a 10-second timeout and catches the exception before writing the content embedding (`services/enrichment_steps.py`, lines 729 and 760–779). Original-source retrieval requires a non-null content embedding (`infrastructure/memory_queries.py`, line 645).

| Run | Witness embedding timeout logged | Post-restart recall packets containing C |
|---|---|---:|
| Retain all | No | 3/3 |
| Erase A | Yes | 0/3 |
| Ingest survivors only | No | 3/3 |

In the erase arm B had no embedding-skip warning and appeared in 3/3 packets. A also timed out, then was intentionally erased. The committed erasure targeted A and its resolved twin. Physical presence of C after deletion was not inspected. The ingest-time failure independently explains why C was ineligible for original-source recall.

Backend log line 24 confirms benchmark mode disabled the maintenance scheduler. Menhir includes a maintenance job for READY episodes missing content embeddings. The harness explicitly ran derived-graph repair after deletion; that job repairs a different kind of record. The five completed derived repairs therefore did not fill C's missing vector. The log identifies the timeout, but does not isolate how much of its elapsed time was gateway queuing versus upstream embedding latency.

Thirteen focused offline tests of ingestion-time timeout handling and source-embedding repair passed. To isolate deletion in future runs, record the target and independent witness UUIDs and verify the expected surviving source is retrievable *before* deletion in that same arm. For a product recovery test, deliberately time out C's embedding, run the installed source-embedding repair, then require C to reappear while the erased ticket stays absent. Report initial indexing failures and recovery latency separately.

## Follow-up verification

The capture runner now saves public recall before deletion for questions with surviving support. It records whether the same probe returned a complete accepted source set before deletion and after restart. Six local checks covered a missing witness, its resolved twin, joint evidence and alternative witnesses.

On disposable Neo4j using the installed wheel, two source episodes were marked READY and one deliberately had no vector. Source recall returned only B. The existing repair wrote one embedding with zero failures, after which source recall returned both B and C. This verifies recovery from a missing vector with a deterministic test embedder. It provides no measurement of the upstream 500-way timeout.
