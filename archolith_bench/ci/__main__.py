"""``python -m archolith_bench.ci``: runs the LME ci CLI from its home in memory_qa/longmemeval."""
import runpy

runpy.run_module("archolith_bench.memory_qa.longmemeval.ci", run_name="__main__", alter_sys=True)
