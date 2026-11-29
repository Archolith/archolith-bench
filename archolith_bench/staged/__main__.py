"""``python -m archolith_bench.staged``: runs the LME staged CLI from its home in memory_qa/longmemeval."""
import runpy

runpy.run_module("archolith_bench.memory_qa.longmemeval.staged", run_name="__main__", alter_sys=True)
