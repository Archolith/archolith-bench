"""``python -m archolith_bench.build``: runs the LME build CLI from its home in memory_qa/longmemeval."""
import runpy

runpy.run_module("archolith_bench.memory_qa.longmemeval.build", run_name="__main__", alter_sys=True)
