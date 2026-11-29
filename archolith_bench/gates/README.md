# Gates

**Area:** gates. **Status:** active, partial. Only the industry suite lives here so far; the planned gates area will also take evidence policy and public-claim generation later.

**What it measures.** Not a model or product metric. `industry.py` maps each archolith product to trusted external benchmark families and launch gates, and reports coverage of that matrix. The registry data is in `core/industry.py`; update it when benchmark standards or product scope change.

**Entry points.**
- CLI: `archolith-bench industry` (`cli.py`).
- Library: `industry.py` (`run_industry_suite`, `print_industry_summary`).

**Fixtures.** None; the matrix is code (`core/industry.py`).

**Results.** JSON and markdown under `--output-dir`; by default a fresh `results/gates/industry/<run_id>/` per run.

**Tests.** `tests/test_industry_benchmarks.py`.
