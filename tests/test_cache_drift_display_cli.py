"""Offline tests for the cache-drift audit display and the CLI abort path."""

from __future__ import annotations

from pathlib import Path

import pytest

from archolith_bench import cli
from archolith_bench.core import api as api_module
from archolith_bench.context_proxy import proxy as proxy_module
from archolith_bench.core.cache_drift import CacheDriftDetected, summarize_cache_drift
from archolith_bench.core.display import APPEND_EPOCH_ARM, print_summary

AUDIT_HEADER = "Provider-Bound Cache Drift Audit"


def _clean_audit() -> dict:
    return summarize_cache_drift([
        {"turn": 1, "trace": {"cache_drift_attempts": [{
            "attempt": "initial", "status": "cold_start",
        }]}},
        {"turn": 2, "trace": {"cache_drift_attempts": [{
            "attempt": "initial", "status": "append_only", "stable_prefix_messages": 2,
        }], "cache_hit_tokens": 512}},
    ])


def _drift_audit() -> dict:
    return summarize_cache_drift([
        {"turn": 1, "trace": {"cache_drift_attempts": [{
            "attempt": "initial", "status": "drift", "first_drift_path": "messages[1].content",
        }]}},
    ])


def _not_audited() -> dict:
    return summarize_cache_drift([])


def _summary_data(arm: str, audit: dict) -> dict:
    return {
        "scenario": "cache_drift_display",
        "budget": None,
        "arm": arm,
        "turns_run": 0,
        "turns_total": 0,
        "aborted": False,
        "summary": {
            "total_direct_input_tokens": 0,
            "total_proxy_input_tokens": 0,
            "total_savings_tokens": 0,
            "overall_savings_ratio": 0.0,
        },
        "turns": [],
        "cache_drift_audit": audit,
    }


@pytest.mark.parametrize("audit", [_clean_audit(), _drift_audit()], ids=["clean", "drift"])
def test_print_summary_prints_clean_and_drift_audits(
    capsys: pytest.CaptureFixture[str], audit: dict,
) -> None:
    print_summary(_summary_data("proxy_plus_filter", audit))

    output = capsys.readouterr().out
    assert AUDIT_HEADER in output
    assert f"Verdict:                  {audit['verdict']}" in output


def test_not_audited_audit_is_skipped_for_another_arm(capsys: pytest.CaptureFixture[str]) -> None:
    print_summary(_summary_data("proxy_plus_filter", _not_audited()))

    assert AUDIT_HEADER not in capsys.readouterr().out


def test_not_audited_audit_is_printed_for_the_append_epoch_arm(
    capsys: pytest.CaptureFixture[str],
) -> None:
    print_summary(_summary_data(APPEND_EPOCH_ARM, _not_audited()))

    output = capsys.readouterr().out
    assert AUDIT_HEADER in output
    assert "NOT_AUDITED" in output


def _proxy_cli_args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "proxy",
        "--scenario", str(tmp_path / "scenario.json"),
        "--arms", "proxy_plus_filter",
        "--proxy", "http://proxy.test/v1",
        "--direct", "http://direct.test/v1",
        "--model", "unit-model",
        "--api-key", "test-key",
        "--output-dir", str(tmp_path / "out"),
        *extra,
    ]


def _stub_proxy_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the proxy subcommand offline: no scenario file, no health or admin calls."""
    scenario = proxy_module.Scenario(
        name="cache_drift_cli", description="d", system_prompt="sp", turns=["hi"],
    )
    monkeypatch.setattr(cli, "Scenario", type("FakeScenario", (), {
        "from_file": staticmethod(lambda _path: scenario),
    }))
    monkeypatch.setattr(cli, "check_proxy_health", lambda _url: {"graph": "connected"})
    monkeypatch.setattr(api_module, "verify_arms_runnable", lambda _url, _arms: None)


def _drift_error(tmp_path: Path) -> CacheDriftDetected:
    return CacheDriftDetected(
        "cache audit failed at turn 2: drift at messages[1].content",
        tmp_path / "cache_drift_failure.json",
    )


def test_cli_aborts_on_cache_drift_at_the_experiment_site(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _stub_proxy_cli(monkeypatch, tmp_path)

    def fake_run_experiment(*_args: object, **_kwargs: object) -> dict:
        raise _drift_error(tmp_path)

    monkeypatch.setattr(proxy_module, "run_experiment", fake_run_experiment)

    with pytest.raises(SystemExit) as exc:
        cli.main(_proxy_cli_args(tmp_path, "--experiment", "drift-experiment"))

    assert exc.value.code == 1
    assert "ABORTED:" in capsys.readouterr().err


def test_cli_aborts_on_cache_drift_at_the_single_scenario_site(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    _stub_proxy_cli(monkeypatch, tmp_path)

    def fake_run_benchmark(*_args: object, **_kwargs: object) -> dict:
        raise _drift_error(tmp_path)

    monkeypatch.setattr(proxy_module, "run_benchmark", fake_run_benchmark)

    with pytest.raises(SystemExit) as exc:
        cli.main(_proxy_cli_args(tmp_path))

    assert exc.value.code == 1
    assert "ABORTED:" in capsys.readouterr().err
