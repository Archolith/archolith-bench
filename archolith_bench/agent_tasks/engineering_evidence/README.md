# Engineering evidence

**Area:** agent_tasks. **Status:** active. The S4+S5 suite is deterministic and offline but imports Menhir modules; the longitudinal sprint has a zero-spend `--dry-run` and a paid live mode that is run by hand.

**What it measures.** Two things. (1) The S4+S5 Engineering Evidence Graph suite (`runner.py`): four pillars that conversational benchmarks cannot exercise (coverage-aware `blast_radius`, stale code-anchor labeling, L4 artifact trust and supersession, git-backed corpus reconciliation), comparing `naive_baseline` with `menhir_s4_s5`. (2) The longitudinal frozen-repo coding sprint (`sprint.py`, `sprint_rubric.py`, `campaign.py`): three arms over four sessions on a pinned OSS repository, scored deterministically, with token and redundant-read accounting. The sprint reuses `agent_tasks.agent_repo_qa` for the pinned repo export, isolated OpenCode homes and the answer contract.

**Entry points.**
- `python scripts/run_engineering_evidence_bench.py [--out results/engineering_evidence_s4_s5.json]` (S4+S5 suite).
- `python scripts/run_longitudinal_sprint_bench.py --dry-run` (default; `--live`, `--repeats` for the v2 campaign).
- `python scripts/rescore_sprint.py --run-dir ... --fixture ... --out-dir ...` (rescore a saved run, no model calls).
- `python scripts/compare_sprint_runs.py` (compare reports; loads `sprint_compare.py` by file so it needs no Menhir).
- Library: `live_executor.py` (OpenCode), `harness_executor.py` (archolith-harness), `server_usage.py`.

**Fixtures.** Sprint fixtures at the repo root: `fixtures/sprint_simonw_llm_764dc386.json`, `fixtures/sprint_smolagents_227ef5e4.json`, `fixtures/sprint_linux_ext4_f4585067.json`. The S4+S5 suite builds its inputs in code.

**Results.** `results/engineering_evidence_s4_s5.json` for the suite; `results/sprint-v2/<fixture>-<run-id>/` for sprint campaigns. The `results/<area>/<benchmark>/<run_id>/` layout comes in a later reorg step.

**Tests.** `tests/test_engineering_evidence_bench.py`, `test_harness_executor.py`, `test_longitudinal_sprint_bench.py`, `test_sprint_v2.py`, `test_sprint_prompts_v21.py`, `test_sprint_sparse_export.py`, and the sprint cases in `test_menhir_release_serving.py`.
