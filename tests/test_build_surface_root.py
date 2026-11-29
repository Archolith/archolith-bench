"""The build's surface fingerprint hashes the serving Menhir tree, not the sibling checkout (#56)."""

from __future__ import annotations

from archolith_bench.memory_qa.longmemeval.build import pipeline


def test_code_facts_fingerprints_the_serving_tree(monkeypatch) -> None:
    seen: list[tuple[list[str], dict[str, str]]] = []

    def fake_out(cmd: list[str], *, env: dict[str, str]) -> tuple[int, str]:
        seen.append((cmd, env))
        return 0, "digest" if "bench_surface.py" in " ".join(cmd) else "abc123"

    monkeypatch.setattr(pipeline, "_out", fake_out)
    s = {"BENCH_PY": "python", "MENHIR_FRONTIER": "/trees/frontier", "BENCH_DIR": "/bench"}
    pipeline.code_facts(s, {"MENHIR_ROOT": "/elsewhere/menhir", "PATH": "x"})

    surface = [env for cmd, env in seen if "bench_surface.py" in " ".join(cmd)]
    assert surface and all(env["MENHIR_ROOT"] == "/trees/frontier" for env in surface)
    assert s["GRAPH_SURFACE_DIGEST"] == "digest"


def test_surface_env_leaves_the_base_untouched() -> None:
    base = {"MENHIR_ROOT": "/elsewhere", "PATH": "x"}
    env = pipeline.surface_env({"MENHIR_FRONTIER": "/trees/frontier"}, base)
    assert env == {"MENHIR_ROOT": "/trees/frontier", "PATH": "x"}
    assert base["MENHIR_ROOT"] == "/elsewhere"
