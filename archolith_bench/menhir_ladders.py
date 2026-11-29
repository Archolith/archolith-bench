"""First-class Menhir capability runners for the archolith-bench CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .core.menhir_source import ensure_menhir_importable
from .core.evidence import (
    EvidenceRecord,
    current_commit,
    menhir_code_provenance,
    menhir_commit_label,
    publish_evidence,
)

if TYPE_CHECKING:
    from .core.ingest_manifest import IngestLedger


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "fixtures"


def _with_provenance(artifact: dict) -> dict:
    """Record which Menhir code produced the artifact (git HEAD + dirty flag of the imported package)."""
    artifact["menhir_provenance"] = menhir_code_provenance()
    return artifact



def run_bootstrap_hygiene(
    fixture_path: Path | None = None,
    *,
    menhir_url: str,
    api_key: str = "",
    ledger: IngestLedger | None = None,
) -> dict:
    """Run the live black-box bootstrap-hygiene probe against a throwaway Menhir.

    *ledger* (an optional ``IngestLedger``) records the namespaces the probe writes and resets.
    """
    from .artifacts.bootstrap_hygiene import DEFAULT_FIXTURE, BootstrapFixture, BootstrapHygieneRunner

    fixture = BootstrapFixture.from_file(fixture_path or DEFAULT_FIXTURE)

    from .core.targets import assert_not_production
    from .clients.menhir_client import HttpMenhirClient

    # Live probe against a real instance would read the operator's memories.
    # Guarded here because the check belongs at every client construction, not
    # only at the CLI call sites.
    assert_not_production(menhir_url)

    print(f"bootstrap-hygiene live target: {menhir_url}")
    with HttpMenhirClient(menhir_url, api_key=api_key) as client:
        return BootstrapHygieneRunner(fixture, client=client, ledger=ledger).run()


def run_r2_facet(
    fixture_path: Path | None = None,
    *,
    no_traces: bool = False,
    facet_scope: str = "all",
) -> dict:
    ensure_menhir_importable()
    from .retrieval.facet.models import DEFAULT_FIXTURE, FacetFixture
    from .retrieval.facet.runner import FacetBenchmarkRunner

    fixture = FacetFixture.from_file(fixture_path or DEFAULT_FIXTURE)
    if facet_scope == "regular":
        fixture = _strip_structural_facets(fixture)
    return _with_provenance(FacetBenchmarkRunner(fixture).run(include_traces=not no_traces))


def run_r3_belief(fixture_path: Path | None = None) -> dict:
    ensure_menhir_importable()
    from .belief_time.r3.models import DEFAULT_FIXTURE, BeliefFixture
    from .belief_time.r3.runner import R3BenchmarkRunner

    fixture = BeliefFixture.from_file(fixture_path or DEFAULT_FIXTURE)
    return _with_provenance(R3BenchmarkRunner(fixture).run())


def run_oracle(fixture_path: Path | None = None, *, no_traces: bool = False) -> dict:
    ensure_menhir_importable()
    from .retrieval.oracle.models import DEFAULT_FIXTURE, OracleFixture
    from .retrieval.oracle.runner import OracleBenchmarkRunner
    from .retrieval.oracle.validate import has_errors, validate_oracle_fixture

    fixture = OracleFixture.from_file(fixture_path or DEFAULT_FIXTURE)
    findings = validate_oracle_fixture(fixture)
    if has_errors(findings):
        raise ValueError("oracle fixture has validation errors: " + "; ".join(str(f) for f in findings))
    return _with_provenance(OracleBenchmarkRunner(fixture).run(include_traces=not no_traces))


def run_intent(fixture_path: Path | None = None) -> dict:
    ensure_menhir_importable()
    from .retrieval.intent.models import DEFAULT_FIXTURE, IntentFixture
    from .retrieval.intent.runner import IntentBenchmarkRunner
    from .retrieval.intent.validate import has_errors, validate_intent_fixture

    fixture = IntentFixture.from_file(fixture_path or DEFAULT_FIXTURE)
    findings = validate_intent_fixture(fixture)
    if has_errors(findings):
        raise ValueError("intent fixture has validation errors: " + "; ".join(str(f) for f in findings))
    return _with_provenance(IntentBenchmarkRunner(fixture).run())


def run_l4_artifacts(
    fixture_path: Path | None = None,
    *,
    neo4j_uri: str | None = None,
    neo4j_user: str = "neo4j",
    neo4j_password: str | None = None,
) -> dict:
    """Live only: seeds and reads artifacts through Menhir's ArtifactService on a throwaway Neo4j."""
    if not neo4j_uri:
        raise ValueError("the L4 ladder runs against a live throwaway Neo4j; pass neo4j_uri (there is no offline mode)")
    if not neo4j_password:
        raise ValueError("the L4 ladder needs the throwaway Neo4j password")
    from .core.targets import assert_not_prod

    assert_not_prod(neo4j_uri)
    ensure_menhir_importable()
    from .artifacts.l4.models import ArtifactFixture
    from .artifacts.l4.runner import DEFAULT_FIXTURE, run_l4_benchmark

    fixture = ArtifactFixture.from_file(fixture_path or DEFAULT_FIXTURE)
    return _with_provenance(
        run_l4_benchmark(fixture, neo4j_uri=neo4j_uri, neo4j_user=neo4j_user, neo4j_password=neo4j_password)
    )


def run_r5_structure_temporal(fixture_path: Path | None = None, *, k: int = 3) -> dict:
    ensure_menhir_importable()
    from .belief_time.r5.runner import DEFAULT_FIXTURE, R5BenchRunner, R5Fixture

    fixture = R5Fixture.from_file(fixture_path or DEFAULT_FIXTURE)
    return _with_provenance(R5BenchRunner(fixture, k=k).run())


def write_json_artifact(artifact: dict, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return out_path


def print_summary(name: str, artifact: dict) -> None:
    print(f"\n{name}: {artifact.get('fixture', 'artifact')}")
    rows = metric_rows_for(name, artifact)
    if not rows:
        print("  (no compact metric rows available)")
        return
    keys = list(rows[0].keys())
    print("  " + " | ".join(keys))
    print("  " + " | ".join("---" for _ in keys))
    for row in rows:
        print("  " + " | ".join(_fmt(row.get(k)) for k in keys))


def publish_menhir_evidence(
    *,
    title: str,
    command: str,
    ability: str,
    fixture_or_live_source: str,
    artifact: dict,
    out_path: Path,
    model_provider: str = "in-process Menhir code on bench fixtures (no model)",
    public_copy_allowed: bool = False,
    caveats: list[str] | None = None,
) -> Path:
    record = EvidenceRecord(
        title=title,
        command=command,
        commit=current_commit(REPO_ROOT),
        menhir_commit=menhir_commit_label(),
        product="menhir",
        ability=ability,
        fixture_or_live_source=fixture_or_live_source,
        model_provider=model_provider,
        environment_caveats=caveats or [
            "The ladder runs real Menhir code in-process on bench fixtures (no backend, no live graph).",
            "Do not use as public launch evidence unless HEADLINE-NUMBERS.md records it as active.",
        ],
        public_copy_allowed=public_copy_allowed,
        metric_rows=metric_rows_for(ability, artifact),
        artifact=artifact,
    )
    return publish_evidence(record, out_path)


def metric_rows_for(kind: str, artifact: dict) -> list[dict[str, Any]]:
    key = kind.lower()
    if "bootstrap" in key or "hygiene" in key:
        return [{"passed": artifact.get("passed"), **artifact.get("metrics", {})}]
    if "facet" in key:
        rows: list[dict[str, Any]] = []
        for mode, conditions in artifact.get("modes", {}).items():
            for condition, data in conditions.items():
                rows.append({"mode": mode, "condition": condition, **_select_metrics(data.get("metrics", {}))})
        return rows
    if "r3" in key or "belief" in key:
        return _condition_rows(artifact, "conditions")
    if "oracle" in key:
        return _condition_rows(artifact, "conditions")
    if "intent" in key:
        ic = artifact.get("intent_correct_at_1", {})
        gate = artifact.get("promotion_gate", {})
        return [{
            "semantic_only": ic.get("semantic_only"),
            "oracle_default_no_intent": ic.get("oracle_default_no_intent"),
            "intent_on": ic.get("intent_on"),
            "shuffle_ablation": ic.get("shuffle_ablation"),
            "graduates": gate.get("graduates"),
        }]
    if "l4" in key or "artifact" in key:
        rows = []
        for task in artifact.get("tasks", []):
            for condition, data in task.get("conditions", {}).items():
                rows.append({"task": task.get("task"), "condition": condition, **data.get("metrics", {})})
        return rows
    if "r5" in key or "structure" in key:
        return _condition_rows(artifact, "conditions")
    return []


def run_smoke(output_dir: Path, *, publish_dir: Path | None = None) -> dict[str, dict]:
    """Run only the ladders that execute real Menhir code in-process (no backend)."""
    runs = {
        "r3-belief": ("belief/currentness", run_r3_belief, "r3_run.json"),
        "r5-structure-temporal": ("structure-temporal blast radius", run_r5_structure_temporal, "r5_run.json"),
        "oracle": ("oracle combiner", run_oracle, "oracle_run.json"),
        "intent": ("intent-aware retrieval", run_intent, "intent_run.json"),
        "r2-facet": ("facet retrieval", run_r2_facet, "facet_run.json"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for name, (ability, fn, filename) in runs.items():
        artifact = fn()
        results[name] = artifact
        write_json_artifact(artifact, output_dir / filename)
        print_summary(name, artifact)
        if publish_dir:
            publish_menhir_evidence(
                title=f"Menhir {name} smoke evidence",
                command=f"archolith-bench menhir {name}",
                ability=ability,
                fixture_or_live_source=str(output_dir / filename),
                artifact=artifact,
                out_path=publish_dir / f"menhir-{name}-smoke.md",
            )
    return results


def _condition_rows(artifact: dict, key: str) -> list[dict[str, Any]]:
    return [
        {"condition": condition, **_select_metrics(data.get("metrics", {}))}
        for condition, data in artifact.get(key, {}).items()
    ]


def _select_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "recall_at_5",
        "exact_string_recall",
        "symbol_recall",
        "stale_hit_rate",
        "wrong_scope_injection_rate",
        "support_sufficiency",
        "current_truth_suppression_accuracy",
        "historical_context_preservation",
        "stale_current_assertion_rate",
        "poisoned_context_injection_rate",
        "failed_approach_surfaced",
        "first_action_quality",
        "culprit_at_1",
        "noise_at_1",
        "latency_ms",
    )
    return {k: metrics[k] for k in keep if k in metrics}


def _strip_structural_facets(fixture):
    import copy

    fx = copy.deepcopy(fixture)
    for memory in fx.memories:
        memory.facets.file, memory.facets.symbol, memory.facets.test = set(), set(), set()
    for query in fx.queries:
        query.facets.file, query.facets.symbol, query.facets.test = set(), set(), set()
    return fx


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
