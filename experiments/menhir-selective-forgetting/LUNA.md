# Luna holdout

This lane runs each of the 24 synthetic holdout stories once. Each story has an erase arm and probes before deletion and after repair and a backend restart. Two Copperfern stories calibrate the paid run. Their combined measured cost, multiplied by 12, must fit the remaining allowance. Both must supply usable pre-delete evidence. Keep interrupted or incomplete observations in the denominator.

Calibration checks that the runner captured a recall packet and reader response for every scheduled pre-delete probe. The scorer evaluates answer accuracy, citations, and marker visibility separately. A deletion that completes synchronously can yield a complete restart observation with zero repair jobs. Such a trial contributes no evidence about asynchronous repair.

The runner uses a previously installed Menhir wheel and the matching source checkout for its test harness. Supply an OpenAI credential to the launcher as an environment variable. Only the loopback gateway receives that key. The backend, repair process and reader use loopback model routes. The gateway sends chat to `gpt-6-luna` through cth.flex with required Flex tier and sends embeddings to `text-embedding-3-small`. Both use a shared $1 spend ledger. Reuse the **same ledger path** across retries. Windows requires `tzdata` for the ledger.

```text
python run_luna.py --source MENHIR_SOURCE --wheel MENHIR_WHEEL --installed-python INSTALLED_MENHIR_PYTHON --flex-source CTH_FLEX_SRC --ledger CAMPAIGN_LEDGER --output NEW_RUN_DIRECTORY
python summarize_luna.py NEW_RUN_DIRECTORY/trials/trials.json
```

The capture includes billable backend usage, reader answers with cited sources, checks on stored and returned marker text, repair records, and worker-boundary evidence when available. The scorer treats incomplete checkpoints as unavailable. It flags differently worded supported answers for blind review. The gateway ledger reports usage-based cost at the configured rates. Raw traces contain the synthetic evidence and local runtime identifiers.

## Decisive campaign

The decisive lane is separate from the historical erase-only launcher. Use a clean Python 3.12
environment with the pinned Menhir wheel installed, the pinned source archive on `PYTHONPATH` for
the harness, and the approved `cth.flex` source on `PYTHONPATH`. Provide the wheel path, the
installed interpreter, and the Flex source explicitly. The campaign output starts empty; it owns
one durable ledger. `OPENAI_API_KEY` goes only to the loopback gateway.

```text
python -m unittest discover -s . -p "test_*.py"
python decisive_p0.py freeze --output OUTPUT --wheel WHEEL --flex-source FLEX_SRC
python decisive_p0.py calibrate --output OUTPUT --wheel WHEEL --flex-source FLEX_SRC
python decisive_run.py p1 --output OUTPUT --source SOURCE --installed-python INSTALLED --wheel WHEEL --flex-source FLEX_SRC
python decisive_report.py OUTPUT
```

Do not run a later lane unless P0 and all four P1 controls pass. With owner approval, run
`decisive_run.py p3` against the saved pilot packets before `decisive_run.py p2`; these commands
take the same paths as P1. P0/P1/P3 share the $0.25 cap. P2 adds at most $1.50 to recorded
prior spend, on the same ledger. P2 requires hand confirmation of store-leak candidates before a
forgetting verdict. Record each candidate as `<story-id>:<index>` in `p2/hand-confirmed.json`
with `confirmed`, `writer`, `field`, and `provenance`; explain false alarms. Rebuild the
report offline with `decisive_report.py`. This also reconciles model/tier telemetry with spend.

D4 requests a strict answer schema. A malformed reply can be retried twice within the same
scheduled sample; its raw reply is captured in `reader-format-errors.jsonl`. Exhausted format
retries are logged separately from abstentions. For an approved fresh P1 restart, archive the
old P1 artifacts and use `--restart-pilot-after ARCHIVE`: the old spend remains on the same
ledger, but no old arms or reader samples are reused. P2 admission also requires a measured
total projection no greater than the approved P2 ceiling.
