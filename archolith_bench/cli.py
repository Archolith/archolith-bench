"""CLI entrypoint for archolith-bench."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from .core.arms import ARMS
from .harness.presets import (
    PresetConflict,
    apply_preset,
    format_preset_list,
    get_preset,
)
from .core.api import API_KEY, DIRECT_URL, MODEL, PROXY_URL, check_proxy_health, send_chat
from .core.display import print_cross_scenario_summary, print_four_way_table, print_summary
from .core.metrics import PRICING_DEFAULTS, PricingModel
from .core.report import save_results
from .core.scenario import Scenario, list_scenarios


# Harness arms when --arms is not given and the benchmark is not a memory benchmark.
_PROXY_DEFAULT_ARMS = "direct,proxy_only,proxy_plus_filter"


_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _run_id_arg(value: str) -> str:
    """argparse type for --run-id: a plain directory name, checked before any work starts."""
    if not _RUN_ID_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(f"must match {_RUN_ID_RE.pattern}: {value!r}")
    return value


def _add_common_proxy_args(parser: argparse.ArgumentParser) -> None:
    """Add shared arguments for proxy and stack subcommands.

    These args are common to both proxy and stack suites:
    scenario selection, budget, turns, endpoints, model, output, api-key,
    fact probes, restart scoring, and pricing configuration.
    """
    parser.add_argument("--scenario", type=Path, help="Path to scenario JSON file")
    parser.add_argument("--all", action="store_true", help="Run all scenarios in scenarios/")
    parser.add_argument("--list", action="store_true", help="List available scenarios and exit")
    parser.add_argument("--budget", type=int, default=None, help="Token budget")
    parser.add_argument("--turns", type=int, default=None, help="Limit number of turns")
    parser.add_argument("--proxy", default=PROXY_URL, help="Proxy URL")
    parser.add_argument("--direct", default=DIRECT_URL, help="Direct upstream URL")
    parser.add_argument("--model", default=MODEL, help="Model to use")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: a fresh results/context_proxy/<suite>/<run_id>/)")
    parser.add_argument("--api-key", default=None, help="API key")
    parser.add_argument("--no-probes", action="store_true", help="Skip fact probes")
    parser.add_argument("--recall-margin", type=float, default=0.05,
                        help="Gate 0 v2 recall non-inferiority margin. Treatment passes when pooled "
                             "recall is within this absolute margin of direct. Default: 0.05")
    parser.add_argument("--kill-criterion", type=float, default=None,
                        help="LEGACY Gate 0 v1 relative-uplift threshold. Supplying this flag selects "
                             "the historical rule: treatment/direct >= 1 + criterion. Omit it for "
                             "the v2 non-inferiority gate")
    parser.add_argument("--no-restart", action="store_true", help="Skip restart/bootstrap scoring")
    parser.add_argument("--no-collapse-abort", action="store_true",
                        help="Don't abort an arm on consecutive short-output turns "
                             "(the collapse guard mis-fires on agentic scenarios with "
                             "legitimately terse tool-continuation responses)")
    parser.add_argument("--poll-interval", type=float, default=3.0,
                        help="Seconds to wait between proxy turn completion and trace fetch")
    parser.add_argument("--provider", default=None,
                        help="Pricing provider. Default: the built-in rates for a known --model "
                             f"(DeepSeek: off-peak). Available: {', '.join(PRICING_DEFAULTS)}")
    parser.add_argument("--pricing-file", type=Path, default=None,
                        help="Path to a JSON file overriding provider pricing rates")


def _add_evidence_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--publish-evidence", type=Path, default=None,
                        help="Optional shared evidence artifact output (.md or .json)")
    parser.add_argument("--public-copy", action="store_true",
                        help="Mark the shared evidence artifact as allowed for public copy")


def _load_pricing(args: argparse.Namespace) -> PricingModel | None:
    """Resolve pricing from --pricing-file, --provider, or a known --model, in that order.

    Returns None for an unknown model with no pricing flag (cost columns are omitted and
    the report caveats accordingly).
    """
    if args.pricing_file:
        with open(args.pricing_file, encoding="utf-8") as f:
            raw = json.load(f)
        return PricingModel(**raw)

    if args.provider:
        provider = args.provider.lower()
        if provider not in PRICING_DEFAULTS:
            print(f"ERROR: Unknown provider '{args.provider}'. "
                  f"Available: {', '.join(PRICING_DEFAULTS)}", file=sys.stderr)
            sys.exit(1)
        return PRICING_DEFAULTS[provider]

    return PRICING_DEFAULTS.get(str(getattr(args, "model", None) or "").lower())


def _resolve_menhir_bearer_key() -> str:
    """Resolve the Menhir bearer token with priority: MENHIR_AGENT_KEY > MENHIR_API_KEY > API_KEY."""
    return os.getenv("MENHIR_AGENT_KEY") or os.getenv("MENHIR_API_KEY") or API_KEY or ""


def _publish_cli_evidence(
    args: argparse.Namespace,
    *,
    title: str,
    product: str,
    ability: str,
    fixture_or_live_source: str,
    model_provider: str,
    environment_caveats: list[str],
    metric_rows: list[dict],
    artifact: dict,
    menhir_provenance: dict | None = None,
) -> None:
    out_path = getattr(args, "publish_evidence", None)
    if not out_path:
        return

    from .core.evidence import (
        EvidenceRecord,
        current_commit,
        publish_evidence,
        served_menhir_commit_label,
    )

    repo_root = Path(__file__).resolve().parents[1]
    record = EvidenceRecord(
        title=title,
        command=getattr(args, "command_text", "archolith-bench"),
        commit=current_commit(repo_root),
        product=product,
        ability=ability,
        fixture_or_live_source=fixture_or_live_source,
        model_provider=model_provider,
        environment_caveats=environment_caveats,
        public_copy_allowed=bool(getattr(args, "public_copy", False)),
        metric_rows=metric_rows,
        artifact=artifact,
        menhir_commit=served_menhir_commit_label(menhir_provenance) if menhir_provenance else "",
    )
    path = publish_evidence(record, out_path)
    print(f"  Shared evidence published to {path}")


def _served_provenance_for(args: argparse.Namespace) -> dict:
    """Provenance of the served Menhir the harness is pointed at (``--menhir-root`` asserts a checkout)."""
    from .core.evidence import served_menhir_provenance

    root = getattr(args, "menhir_root", None)
    prov = served_menhir_provenance(
        menhir_url=getattr(args, "menhir_url", None),
        menhir_root=Path(root) if root else None,
    )
    if prov["source"] == "unknown":
        print(
            "  note: Menhir commit unknown for this served Menhir; pass --menhir-root <checkout> "
            "to record the code it claims to run",
            file=sys.stderr,
        )
    return prov


def _write_run_ingest_manifest(
    out_path: Path | str,
    *,
    kind: str,
    graph: dict,
    menhir: dict | None,
    inputs: dict,
    outputs: dict | None = None,
    status: str = "completed",
) -> Path | None:
    """Write ``<out stem>.ingestion-manifest.json`` next to a run's evidence file (never fails the run).

    Named after the evidence file so runs sharing a results directory keep separate manifests.
    *graph* is ``IngestLedger.graph()``: what the run wrote and what its resets confirmed removed.
    *status* is ``failed`` for a run that raised after it started ingesting.
    """
    from .core.ingest_manifest import write_ingest_manifest_safely
    from .core.ingest_manifest_paths import manifest_path_for

    return write_ingest_manifest_safely(
        manifest_path_for(out_path, area="", benchmark=""),
        kind=kind,
        graph=graph,
        menhir=menhir,
        sections={"inputs": inputs, "outputs": outputs or {}},
        status=status,
    )


def _harness_out_path(args: argparse.Namespace, adapter) -> Path:  # noqa: ANN001
    """The harness evidence path: --out, else ``harness_<id>.<json|md>`` in the run dir."""
    suffix = "json" if args.format == "json" else "md"
    return args.out or (_resolve_output_dir(args, *_adapter_area(adapter)) / f"harness_{adapter.benchmark_id}.{suffix}")


def _memory_checkpoint_path(args: argparse.Namespace, adapter, output_dir: Path) -> Path:  # noqa: ANN001
    from .harness import checkpoint_path_for
    from .memory_qa.longmemeval.checkpoint import checkpoint_prompt_tag

    return checkpoint_path_for(
        output_dir, adapter.benchmark_id, args.model,
        prompt_tag=checkpoint_prompt_tag(
            adapter, drill_down=getattr(args, "drill_down", False),
            counted_authority_only=getattr(args, "counted_authority_only", False),
            source_memories=getattr(args, "source_memories", False),
            official_judge=getattr(args, "scorer", "containment") == "llm-judge"),
    )


def _require_recall_check(args: argparse.Namespace, adapter, arms: list[str], checkpoint) -> None:  # noqa: ANN001
    """Exit 2 before any paid call when a large judged recall-only run skipped the free recall check."""
    from .memory_qa.longmemeval.lib.recall_gate import Refused, check_harness, save_record

    runs, reason = getattr(args, "recall_check", None), getattr(args, "no_recall_check", None)
    applies = (adapter.benchmark_id == "longmemeval-menhir" and getattr(args, "recall_only", False)
               and getattr(args, "scorer", "containment") == "llm-judge")
    if not applies:
        if runs:
            print("ERROR: --recall-check applies to longmemeval-menhir with --recall-only "
                  "--scorer llm-judge", file=sys.stderr)
            sys.exit(2)
        return
    items = adapter.load_items(args.subset, args.limit)
    ids = [str(item.get("question_id") or f"item-{i}") for i, item in enumerate(items)]
    recall_arms = [a for a in arms if a != "no_memory"]
    done = {i for i in ids if checkpoint and all(checkpoint.get(a, i) for a in recall_arms)}
    try:
        record = check_harness(
            items=items, done=done, arms=arms, drill_down=getattr(args, "drill_down", False),
            settings={
                "recall_limit": args.recall_limit,
                "source_memories": getattr(args, "source_memories", False),
                "counted_authority_only": getattr(args, "counted_authority_only", False),
                "namespace_template": getattr(args, "namespace_template", "lme-{question_id}"),
            },
            checkpoint_name=_memory_checkpoint_path(args, adapter, Path()).name,
            runs=tuple(runs) if runs else None, skip_reason=reason,
        )
    except Refused as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
    if record:
        save_record(_resolve_output_dir(args, *_adapter_area(adapter)), record)


def _stamp_served_provenance(out_path: Path, prov: dict, output_format: str) -> None:
    """Add ``menhir_provenance`` to an already-written evidence file (JSON key / markdown section)."""
    out_path = Path(out_path)
    if not out_path.is_file():
        return
    if output_format == "json":
        data = json.loads(out_path.read_text(encoding="utf-8"))
        data["menhir_provenance"] = prov
        out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return
    with open(out_path, "a", encoding="utf-8") as f:
        f.write("\n## Menhir provenance\n\n```json\n" + json.dumps(prov, indent=2) + "\n```\n")


def _print_recall_gate(verdict: dict) -> None:
    """Print a version-aware Gate 0 recall verdict block."""
    if verdict.get("gate_type") == "legacy_relative_uplift":
        print(f"\n  Gate 0 v1 (legacy relative uplift, threshold {verdict['kill_criterion']}):")
    else:
        print(f"\n  Gate 0 v2 (recall non-inferiority, margin {verdict['noninferiority_margin']}):")
    if not verdict.get("evaluated"):
        print(f"    INCONCLUSIVE: {verdict['reason']}")
        return
    print(f"    verdict:               {verdict['verdict']}")
    print(f"    avg direct recall:     {verdict['avg_direct_recall']}")
    print(f"    avg arm recall:        {verdict['avg_arm_recall']}")
    if verdict.get("gate_type") == "legacy_relative_uplift":
        print(f"    recall preservation:   {verdict['recall_preservation']} "
              f"(required >= {verdict['required_preservation']})")
    else:
        print(f"    recall delta:          {verdict['recall_delta']} "
              f"(arm required >= {verdict['required_arm_recall']})")
    print(f"    probes pooled:         {verdict['total_probes']}")
    if verdict.get("skipped_probes"):
        print(f"    probes deferred:       {verdict['skipped_probes']}")


def _validate_recall_gate_args(args: argparse.Namespace) -> None:
    if not 0 <= args.recall_margin <= 1:
        print("ERROR: --recall-margin must be between 0 and 1", file=sys.stderr)
        sys.exit(1)
    if args.kill_criterion is not None and args.kill_criterion < 0:
        print("ERROR: --kill-criterion must be >= 0", file=sys.stderr)
        sys.exit(1)


def _evaluate_configured_recall_gate(runs: list[dict], args: argparse.Namespace) -> dict:
    from .context_proxy.proxy import evaluate_kill_criterion, evaluate_recall_gate
    if args.kill_criterion is not None:
        return evaluate_kill_criterion(runs, args.kill_criterion)
    return evaluate_recall_gate(runs, args.recall_margin)


def _proxy_metric_rows(results: list[dict]) -> list[dict]:
    rows = []
    for item in results:
        summary = item.get("summary", {})
        quality = item.get("quality", {})
        task_success = quality.get("task_success", {})
        rows.append({
            "scenario": item.get("scenario"),
            "arm": item.get("arm") or item.get("stack_arm"),
            "turns": item.get("turns_run"),
            "savings_ratio": summary.get("overall_savings_ratio"),
            "direct_tokens": summary.get("total_direct_input_tokens"),
            "arm_tokens": summary.get("total_proxy_input_tokens"),
            # Quality metrics first-class next to cost (cache-respecting
            # Phase 0): recall preservation and cache-hit-rate per arm.
            "avg_direct_recall": quality.get("avg_direct_recall"),
            "avg_arm_recall": quality.get("avg_arm_recall"),
            "recall_preservation": quality.get("recall_preservation"),
            "cache_hit_rate": summary.get("cache_hit_rate"),
            "task_success_rate": task_success.get("arm_success_rate"),
            "quality_score": quality.get("score"),
        })
    return rows


def _filter_metric_rows(data: dict) -> list[dict]:
    return [
        {
            "category": row.get("category"),
            "samples": row.get("samples"),
            "raw_tokens": row.get("total_raw_tokens"),
            "filtered_tokens": row.get("total_filtered_tokens"),
            "savings_ratio": row.get("savings_ratio"),
        }
        for row in data.get("per_category", [])
    ]


def _audit_metric_rows(data: dict) -> list[dict]:
    return [
        {
            "server": row.get("server"),
            "before_tokens": row.get("before_tokens"),
            "after_tokens": row.get("after_tokens"),
            "token_change_pct": row.get("token_change_pct"),
            "status": row.get("status"),
        }
        for row in data.get("per_server", [])
    ]


def _harness_metric_rows(data: dict) -> list[dict]:
    rows = [
        {
            "arm": arm,
            "n": result.get("n"),
            "score": result.get("score"),
            "input_tokens": result.get("input_tokens"),
            "output_tokens": result.get("output_tokens"),
            "cost_usd": result.get("cost_usd"),
        }
        for arm, result in data.get("arms", {}).items()
    ]
    for arm, delta in data.get("deltas", {}).items():
        rows.append({
            "arm": f"delta:{arm}",
            "score": delta.get("score_delta"),
            "input_tokens": delta.get("input_token_reduction_pct"),
            "cost_usd": delta.get("cost_reduction_pct"),
        })
    return rows


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(
        prog="archolith-bench",
        description="Unified benchmark suite for the archolith product family",
    )
    subparsers = parser.add_subparsers(dest="suite", help="Benchmark suite to run")

    # ---- proxy subcommand ----
    proxy_p = subparsers.add_parser("proxy", help="Proxy suite: multi-turn token savings + continuity")
    _add_common_proxy_args(proxy_p)
    proxy_p.add_argument("--arms", type=str, default="proxy_plus_filter",
                         help=f"Comma-separated arms to run. Available: {', '.join(ARMS)}")
    proxy_p.add_argument("--budgets", type=str, default=None,
                         help="Comma-separated budgets for matrix run (e.g., 4000,8000,15000)")
    proxy_p.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    proxy_p.add_argument("--run-id", default=None, type=_run_id_arg,
                         help="Run dir name under results/context_proxy/proxy/; required by --resume "
                              "unless --output-dir is given")
    proxy_p.add_argument("--experiment", type=str, default=None,
                         help="Named experiment -- snapshots proxy config, saves to experiments/<name>/")
    proxy_p.add_argument("--config", type=str, default=None,
                         help="JSON proxy config overrides")
    _add_evidence_args(proxy_p)

    # ---- filter subcommand ----
    filter_p = subparsers.add_parser("filter", help="Filter suite: compression-ratio measurement via archolith-filter")
    filter_p.add_argument("--corpora", type=Path, default=Path("corpora"),
                          help="Path to corpora directory (default: corpora/)")
    filter_p.add_argument("--format", choices=["markdown", "json"], default="markdown",
                          help="Output format (default: markdown)")
    filter_p.add_argument("--output-dir", type=Path, default=None,
                          help="Output directory (default: a fresh results/context_proxy/filter/<run_id>/)")
    _add_evidence_args(filter_p)

    # ---- stack subcommand ----
    stack_p = subparsers.add_parser("stack", help="Stack suite: four-way comparison (direct/filter/proxy/proxy+filter)")
    _add_common_proxy_args(stack_p)
    _add_evidence_args(stack_p)

    # ---- audit subcommand ----
    audit_p = subparsers.add_parser("audit", help="Audit suite: MCP token-waste before/after comparison")
    audit_p.add_argument("--before", type=Path, required=True,
                         help="Path to 'before' JSON audit report")
    audit_p.add_argument("--after", type=Path, required=True,
                         help="Path to 'after' JSON audit report")
    audit_p.add_argument("--format", choices=["markdown", "json", "report"], default="report",
                         help="Output format (default: report)")
    audit_p.add_argument("--output-dir", type=Path, default=None,
                         help="Output directory (default: a fresh results/context_proxy/audit/<run_id>/)")
    _add_evidence_args(audit_p)

    # ---- industry subcommand ----
    industry_p = subparsers.add_parser(
        "industry",
        help="Industry benchmark coverage matrix for launch-readiness claims",
    )
    industry_p.add_argument("--product", default=None,
                            help="Filter by product, e.g. archolith-context")
    industry_p.add_argument("--suite", dest="benchmark_suite", default=None,
                            help="Filter by suite, e.g. proxy/filter/audit")
    industry_p.add_argument("--launch-only", action="store_true",
                            help="Only include launch-relevant implemented/candidate benchmarks")
    industry_p.add_argument("--format", choices=["markdown", "json"], default="markdown",
                            help="Output format (default: markdown)")
    industry_p.add_argument("--output-dir", type=Path, default=None,
                            help="Output directory for generated registry files "
                                 "(default: a fresh results/gates/industry/<run_id>/)")
    industry_p.add_argument("--out", type=Path, default=None,
                            help="Optional explicit output file")
    _add_evidence_args(industry_p)

    # ---- harness subcommand ----
    harness_p = subparsers.add_parser(
        "harness",
        help="Run an official external benchmark as a direct-vs-proxy A/B",
    )
    harness_p.add_argument("benchmark_id", nargs="?", default=None,
                           help="Benchmark id, e.g. longbench-v2 (omit with --list)")
    harness_p.add_argument("--list", action="store_true", dest="list_adapters",
                           help="List available harness adapters and exit")
    harness_p.add_argument("--preset", default=None,
                           help="Named smoke preset (see --list-presets). Sets benchmark id, "
                                "subset, limit and arms; explicit flags still win.")
    harness_p.add_argument("--list-presets", action="store_true", dest="list_presets",
                           help="List available smoke presets and exit")
    harness_p.add_argument("--arms", default=None,
                           help="Comma-separated experiment arms (default: "
                                f"{_PROXY_DEFAULT_ARMS}; memory benchmarks: their default memory arms)")
    harness_p.add_argument("--subset", default=None, help="Benchmark subset/domain filter")
    harness_p.add_argument("--limit", type=int, default=None, help="Max tasks to run")
    harness_p.add_argument("--model", default=MODEL, help="Model id for inference")
    harness_p.add_argument("--offline-fixture", type=Path, default=None,
                           help="read a bundled sample instead of the dataset; still calls the live proxy/model")
    harness_p.add_argument("--menhir-url", default=None,
                           help="Memory benchmarks: throwaway menhir base URL (refuses prod-looking targets)")
    harness_p.add_argument("--menhir-root", type=Path, default=None,
                           help="Menhir git checkout the served --menhir-url claims to run; recorded "
                                "as menhir_provenance (source=asserted-root, not verified against the server)")
    harness_p.add_argument("--neo4j-uri", default="bolt://localhost:7688",
                           help="menhir-scalar-state: throwaway Neo4j bolt URI to verify shadow Views "
                                "over (refuses prod port 7687; default bolt://localhost:7688)")
    harness_p.add_argument("--neo4j-user", default="neo4j",
                           help="menhir-scalar-state: throwaway Neo4j user (default neo4j)")
    harness_p.add_argument("--neo4j-password", default="benchthrowaway",
                           help="menhir-scalar-state: throwaway Neo4j password (default benchthrowaway)")
    harness_p.add_argument("--scalar-max-wait-s", type=float, default=180.0,
                           help="menhir-scalar-state: max seconds to wait for the background scheduler "
                                "to materialize scalar_state Views (default 180)")
    harness_p.add_argument("--scalar-no-cleanup", action="store_true",
                           help="menhir-scalar-state: do NOT tear down the seeded namespace after the "
                                "run, so the graph can be inspected over bolt (debugging)")
    harness_p.add_argument("--scalar-fixture", choices=["default", "third-party"], default="default",
                           help="menhir-scalar-state: fixture set -- 'default' (first-person, 9 kinds + "
                                "advisory/control) or 'third-party' (named 'Alice' subject, Lever 3 "
                                "binder-isolation experiment)")
    harness_p.add_argument("--recall-limit", type=int, default=20,
                           help="Memory benchmarks: how many memory snippets to recall per question "
                                "(default 20; was 10 before the o500 best-candidate prompt A/B)")
    harness_p.add_argument("--resume", action="store_true",
                           help="Memory benchmarks: checkpoint each item and skip already-completed "
                                "items on rerun (survives crashes/rate-limit aborts). Rerun the same command.")
    harness_p.add_argument("--scorer", choices=["containment", "llm-judge"], default="containment",
                           help="Memory benchmarks: 'containment' (fast, offline) or 'llm-judge' "
                                "(LongMemEval protocol; comparable to published Mem0/Zep numbers).")
    harness_p.add_argument("--no-unofficial-judge", action="store_true",
                           help="llm-judge + LongMemEval: skip the extra unofficial (substance) judge "
                                "that re-grades official-wrong items; reported separately otherwise.")
    harness_p.add_argument("--judge-model", default="gpt-6-luna",
                           help="llm-judge: grader model (default gpt-6-luna; use gpt-4o for paper-fidelity)")
    harness_p.add_argument("--judge-url", default=None,
                           help="llm-judge: grader base URL (default: UPSTREAM_BASE_URL/OpenAI)")
    harness_p.add_argument("--judge-api-key", default=None,
                           help="llm-judge: grader API key (default: OPENAI_API_KEY env)")
    harness_p.add_argument("--confirm-menhir-reset", action="store_true",
                           help="Allow memory benchmarks to reset throwaway Menhir groups after each item")
    harness_p.add_argument("--dry-run-menhir-reset", action="store_true",
                           help="Print Menhir group resets without performing them")
    harness_p.add_argument("--recall-only", action="store_true",
                           help="Memory benchmarks: recall against a PRE-BUILT graph in stable "
                                "per-question namespaces (--namespace-template). Skips ingest AND "
                                "reset, so no --confirm-menhir-reset is needed. Use after the graph "
                                "is ingested+enriched once (the LongMemEval Mode-B recall-only A/B).")
    harness_p.add_argument("--drill-down", action="store_true",
                           help="Memory benchmarks, with --recall-only: when Menhir collapses a "
                                "scalar View to 'built from N items', show its drill-down line and "
                                "give the answer model the get_scalar_view_items tool (with a "
                                "prompt note to use it as needed) to page through those items.")
    harness_p.add_argument("--counted-authority-only", action="store_true",
                           help="Memory benchmarks: Menhir verdicts from counted Views (basis "
                                "'counted', advisory) no longer mark the other memories "
                                "non-authoritative; they render after the memories, outside "
                                "--recall-limit (at most 3). Other verdicts are unchanged.")
    harness_p.add_argument("--source-memories", action=argparse.BooleanOptionalAction, default=True,
                           help="Memory benchmarks: render Menhir's source memories (raw episodes, "
                                "oldest first, as its build_context does) as one block after the "
                                "memories, outside --recall-limit (default on; was off before the "
                                "o500 A/B). Menhir sends them when MENHIR_FRONTIER_SOURCE_MEMORIES "
                                "is on (its default). --no-source-memories restores the old context.")
    harness_p.add_argument("--recall-trace", action="store_true", default=False,
                           help="Memory benchmarks: ask Menhir for the per-candidate retrieval trace "
                                "and store a compact content-free copy per item in the checkpoint "
                                "'recall_trace'. Diagnostic only; does not change answers or the "
                                "checkpoint name.")
    harness_p.add_argument("--namespace-template", default="lme-{question_id}",
                           help="Recall-only: namespace per item, formatted with {question_id} "
                                "(default: lme-{question_id}, matching _ingest_lme.py).")
    from .memory_qa.longmemeval.lib.recall_gate import FREE_LIMIT, add_skip_arg

    recall_check = harness_p.add_mutually_exclusive_group()
    recall_check.add_argument("--recall-check", nargs=2, type=Path, default=None, metavar=("BASE", "NEW"),
                              help="LongMemEval, --recall-only with llm-judge: check a capture of the recall "
                                   "about to be scored (NEW) against an earlier run or capture (BASE) first. "
                                   f"This or --no-recall-check is required above {FREE_LIMIT} unscored questions")
    add_skip_arg(recall_check)
    harness_p.add_argument("--no-record-turn-evidence", action="store_true",
                           help="Memory benchmarks: skip capturing user turns as :TurnEvidence "
                                "before ingest. With this set, Menhir's scalar lane receives NO "
                                "user input at all (its legacy typed-scalar fallback is removed); "
                                "results are only valid for non-scalar arms.")
    harness_p.add_argument("--format", choices=["markdown", "json"], default="markdown",
                           help="Evidence output format (default: markdown)")
    harness_p.add_argument("--output-dir", type=Path, default=None,
                           help="Output directory for evidence and checkpoints "
                                "(default: a fresh results/<area>/<benchmark>/<run_id>/)")
    harness_p.add_argument("--run-id", default=None, type=_run_id_arg,
                           help="Run dir name under results/<area>/<benchmark>/; required by "
                                "--resume unless --output-dir is given")
    harness_p.add_argument("--out", type=Path, default=None,
                           help="Optional explicit evidence output file")
    _add_evidence_args(harness_p)

    # ---- dashboard subcommand ----
    dash_p = subparsers.add_parser("dashboard", help="Live view of in-progress memory runs (reads checkpoints)")
    dash_p.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="Directory holding .checkpoint_*.jsonl files (default: results)")
    dash_p.add_argument("--menhir-url", default=None,
                        help="Throwaway menhir base URL to probe for live activity (e.g. http://localhost:8101)")
    dash_p.add_argument("--interval", type=float, default=5.0,
                        help="Refresh interval seconds (default: 5)")
    dash_p.add_argument("--once", action="store_true", help="Print a single snapshot and exit")
    dash_p.add_argument("--total-items", type=int, default=None,
                        help="Per-arm item total for the progress bar (default: inferred from variant)")
    dash_p.add_argument("--serve", action="store_true",
                        help="Serve an auto-refreshing web dashboard instead of the terminal view")
    dash_p.add_argument("--host", default="127.0.0.1", help="Web dashboard bind host (default: 127.0.0.1)")
    dash_p.add_argument("--port", type=int, default=8200, help="Web dashboard port (default: 8200)")
    dash_p.add_argument("--items", type=int, default=20,
                        help="Turn-by-turn feed length: latest N item results per run (default: 20)")
    dash_p.add_argument(
        "--scalar-neo4j-uri",
        default=os.getenv("LME_DASHBOARD_NEO4J_URI"),
        help="Enable the read-only one-task scalar viewer against this Bolt URI "
             "(env: LME_DASHBOARD_NEO4J_URI)",
    )
    dash_p.add_argument(
        "--scalar-neo4j-user",
        default=os.getenv("LME_DASHBOARD_NEO4J_USER", "neo4j"),
        help="Scalar viewer Neo4j user (env: LME_DASHBOARD_NEO4J_USER; default: neo4j)",
    )
    dash_p.add_argument(
        "--scalar-neo4j-password",
        default=os.getenv("LME_DASHBOARD_NEO4J_PASSWORD"),
        help="Scalar viewer Neo4j password (prefer env: LME_DASHBOARD_NEO4J_PASSWORD)",
    )
    dash_p.add_argument(
        "--scalar-telemetry-db",
        type=Path,
        default=(
            Path(os.environ["LME_DASHBOARD_TELEMETRY_DB"])
            if os.getenv("LME_DASHBOARD_TELEMETRY_DB")
            else None
        ),
        help="Optional Menhir telemetry DB for exact k-sample vote receipts "
             "(env: LME_DASHBOARD_TELEMETRY_DB)",
    )
    dash_p.add_argument(
        "--scalar-task",
        default=os.getenv("LME_DASHBOARD_SCALAR_TASK"),
        help="Namespace selected when the scalar viewer opens (e.g. lme-01493427)",
    )
    dash_p.add_argument("--active-within", type=float, default=300.0,
                        help="Only show runs whose checkpoint was written within N seconds "
                             "(active sessions). 0 = show all runs including finished ones (default: 300)")

    # ---- extraction-bench subcommand ----
    ext_p = subparsers.add_parser("extraction-bench",
                                  help="BENCH PROTOTYPE (not Menhir): replay a bench copy of the extraction pipeline to shortlist models")
    ext_p.add_argument("--repeats", type=int, default=1,
                       help="Replay the corpus N times to amplify sustained load (default 1)")
    ext_p.add_argument("--targets-file", type=Path, default=None,
                       help="JSON list of {label,base_url,api_key_env,model} to add to the defaults")
    ext_p.add_argument("--exclude", default=None,
                       help="Comma-separated substrings; skip any target whose label/model matches "
                            "(e.g. 'gpt-5' to drop slow reasoning models)")
    ext_p.add_argument("--all", action="store_true",
                       help="Benchmark the full candidate sweep instead of just the blessed "
                            "keepers (gpt-4.1-nano + qwen3-next-80b)")
    ext_p.add_argument("--out", type=Path, default=None, help="Optional evidence output file")
    _add_evidence_args(ext_p)

    # ---- ports subcommand ----
    ports_p = subparsers.add_parser("ports", help="Index running stack processes by label + port")
    ports_p.add_argument("--all", action="store_true", dest="show_all",
                         help="Show every listening port, not just menhir/neo4j/bench/etc.")
    ports_p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON")

    from .agent_tasks.agent_repo_qa.cli import add_parser as _add_agent_repo_qa

    _add_agent_repo_qa(subparsers)

    # ---- menhir subcommand group ----
    menhir_p = subparsers.add_parser("menhir", help="Menhir capability evidence runners")
    menhir_sub = menhir_p.add_subparsers(dest="menhir_command", help="Menhir command")
    menhir_sub.add_parser("list", help="List Menhir capabilities and evidence gates")

    smoke_p = menhir_sub.add_parser("smoke", help="Run the Menhir ladders that execute real Menhir code in-process (no backend)")
    smoke_p.add_argument("--output-dir", type=Path, default=None,
                         help="Default: a fresh results/smoke/menhir/<run_id>/")
    smoke_p.add_argument("--publish-dir", type=Path, default=None,
                         help="Optional directory for tracked evidence markdown")

    hygiene_p = menhir_sub.add_parser(
        "bootstrap-hygiene", help="Gate recent/bootstrap scope hygiene"
    )
    hygiene_p.add_argument(
        "--fixture", type=Path, default=None,
        help="Default: the benchmark's bundled fixture (artifacts/bootstrap_hygiene/fixtures/)",
    )
    hygiene_p.add_argument("--menhir-url", default=None, help="Throwaway Menhir URL for live black-box mode")
    hygiene_p.add_argument("--menhir-root", type=Path, default=None,
                           help="Menhir git checkout the served --menhir-url claims to run; recorded "
                                "as menhir_provenance (source=asserted-root, not verified against the server)")
    hygiene_p.add_argument("--confirm-menhir-reset", action="store_true")
    hygiene_p.add_argument("--out", type=Path, default=None,
                           help="Default: results/artifacts/bootstrap_hygiene/<run_id>/menhir-bootstrap-hygiene.json")
    hygiene_p.set_defaults(results_target=("artifacts", "bootstrap_hygiene", "menhir-bootstrap-hygiene.json"))

    def add_menhir_run_args(p: argparse.ArgumentParser, area: str, benchmark: str, filename: str) -> None:
        p.add_argument("fixture", nargs="?", default=None, help="Optional fixture JSON")
        p.add_argument("--out", type=Path, default=None,
                       help=f"JSON artifact output (default: results/{area}/{benchmark}/<run_id>/{filename})")
        p.set_defaults(results_target=(area, benchmark, filename))
        p.add_argument("--publish-evidence", type=Path, default=None,
                       help="Optional tracked evidence output (.md or .json)")
        p.add_argument("--public-copy", action="store_true",
                       help="Mark the evidence as allowed for public copy")

    r2_p = menhir_sub.add_parser("r2-facet", help="Run Menhir R2 facet retrieval ladder")
    add_menhir_run_args(r2_p, "retrieval", "facet", "facet_run.json")
    r2_p.add_argument("--no-traces", action="store_true")
    r2_p.add_argument("--facet-scope", choices=["all", "regular"], default="all")

    r3_p = menhir_sub.add_parser("r3-belief", help="Run Menhir R3 belief/currentness ladder")
    add_menhir_run_args(r3_p, "belief_time", "r3", "r3_run.json")

    oracle_p = menhir_sub.add_parser("oracle", help="Run Menhir oracle combiner ladder")
    add_menhir_run_args(oracle_p, "retrieval", "oracle", "oracle_run.json")
    oracle_p.add_argument("--no-traces", action="store_true")

    intent_p = menhir_sub.add_parser("intent", help="Run Menhir intent routing ladder")
    add_menhir_run_args(intent_p, "retrieval", "intent", "intent_run.json")

    l4_p = menhir_sub.add_parser("l4-artifacts", help="Run Menhir L4 institutional artifact ladder")
    add_menhir_run_args(l4_p, "artifacts", "l4", "l4_run.json")
    l4_p.add_argument("--neo4j-uri", default=None,
                      help="Throwaway Neo4j bolt URI (live only; default: $BENCH_L4_NEO4J_URI)")
    l4_p.add_argument("--neo4j-user", default=None, help="Default: $BENCH_L4_NEO4J_USER or neo4j")
    l4_p.add_argument("--neo4j-password", default=None, help="Default: $BENCH_L4_NEO4J_PASSWORD")
    l4_p.add_argument("--confirm-menhir-reset", action="store_true",
                      help="Acknowledge the ladder writes and deletes artifact nodes on that Neo4j")

    r5_p = menhir_sub.add_parser("r5-structure-temporal", help="Run Menhir R5 structure-temporal ladder")
    add_menhir_run_args(r5_p, "belief_time", "r5", "r5_run.json")
    r5_p.add_argument("--k", type=int, default=3)

    lme_p = menhir_sub.add_parser("longmemeval", help="Run LongMemEval Menhir memory benchmark")
    lme_p.add_argument("--menhir-url", required=True,
                       help="Throwaway Menhir URL (live only; there is no offline mode)")
    lme_p.add_argument("--limit", type=int, default=None)
    lme_p.add_argument("--subset", default=None)
    lme_p.add_argument("--model", default=MODEL)
    lme_p.add_argument("--output-dir", type=Path, default=None,
                       help="Default: a fresh results/memory_qa/longmemeval/<run_id>/")
    lme_p.add_argument("--out", type=Path, default=None)
    lme_p.add_argument("--format", choices=["markdown", "json"], default="markdown")
    _add_evidence_args(lme_p)

    # ---- report subcommand ----
    report_p = subparsers.add_parser("report", help="Generate BENCHMARKS.md from results/")
    report_p.add_argument("--out", type=Path, default=Path("BENCHMARKS.md"),
                          help="Output file path (default: BENCHMARKS.md)")
    report_p.add_argument("--results-dir", type=Path, default=Path("results"),
                          help="Directory containing results/ JSON files")
    report_p.add_argument("--format", choices=["markdown"], default="markdown",
                          help="Output format (default: markdown)")

    args = parser.parse_args(argv)
    args.command_text = "archolith-bench" + (f" {' '.join(raw_argv)}" if raw_argv else "")

    if not args.suite:
        parser.print_help()
        sys.exit(1)

    # Presets are resolved here rather than in _run_harness because deciding
    # whether a flag was passed explicitly needs the parser's defaults.
    if args.suite == "harness":
        if getattr(args, "list_presets", False):
            print(format_preset_list())
            return
        if getattr(args, "preset", None):
            try:
                preset = get_preset(args.preset)
            except KeyError as e:
                print(f"ERROR: {e}", file=sys.stderr)
                sys.exit(1)
            try:
                applied = apply_preset(preset, args, harness_p)
            except PresetConflict as e:
                print(f"ERROR: {e}", file=sys.stderr)
                sys.exit(1)
            print(f"Preset {preset.name}: {preset.description}")
            if applied:
                print(f"  set: {', '.join(applied)}")
            if preset.requires:
                print(f"  this preset still needs: {' '.join(preset.requires)}")

    if args.suite == "proxy":
        _run_proxy(args)
    elif args.suite == "filter":
        _run_filter(args)
    elif args.suite == "stack":
        _run_stack(args)
    elif args.suite == "audit":
        _run_audit(args)
    elif args.suite == "industry":
        _run_industry(args)
    elif args.suite == "harness":
        _run_harness(args)
    elif args.suite == "dashboard":
        _run_dashboard(args)
    elif args.suite == "extraction-bench":
        _run_extraction_bench(args)
    elif args.suite == "ports":
        _run_ports(args)
    elif args.suite == "menhir":
        _run_menhir(args, harness_defaults=harness_p.parse_args([]))
    elif args.suite == "report":
        _run_report(args)
    elif args.suite in ("agent-repo-qa", "beacon-eval"):
        from .agent_tasks.agent_repo_qa.cli import run as _run_agent_repo_qa

        sys.exit(_run_agent_repo_qa(args))
    else:
        print(f"Unknown suite: {args.suite}")
        sys.exit(1)


def _run_proxy(args: argparse.Namespace) -> None:
    from .context_proxy.proxy import run_benchmark, run_experiment
    from .core.api import ArmPreflightError, filter_setting_for_arm, verify_arms_runnable
    from .core.cache_drift import CacheDriftDetected

    if args.list:
        print("Available scenarios:")
        for p in list_scenarios():
            s = Scenario.from_file(p)
            print(f"  {p.name:<25} {s.name:<15} {len(s.turns)} turns  "
                  f"{len(s.fact_probes)} probes  {s.description[:60]}")
        return

    api_key = args.api_key or API_KEY
    pricing = _load_pricing(args)

    arm_names = [a.strip() for a in args.arms.split(",")]
    for arm_name in arm_names:
        if arm_name not in ARMS:
            print(f"ERROR: Unknown arm '{arm_name}'. Available: {', '.join(ARMS)}", file=sys.stderr)
            sys.exit(1)

    _validate_recall_gate_args(args)

    scenarios: list[Scenario] = []
    if args.all:
        scenarios = [Scenario.from_file(p) for p in list_scenarios()]
    elif args.scenario:
        scenarios = [Scenario.from_file(args.scenario)]
    else:
        print("ERROR: Specify --scenario <file> or --all", file=sys.stderr)
        sys.exit(1)

    budgets: list[int | None] = [args.budget]
    if args.budgets:
        budgets = [int(b.strip()) for b in args.budgets.split(",")]

    print(f"Proxy suite: {len(scenarios)} scenario(s) x {len(arm_names)} arm(s) x {len(budgets)} budget(s)")
    print(f"  Proxy:  {args.proxy}")
    print(f"  Direct: {args.direct}")
    print(f"  Model:  {args.model}")
    print(f"  Arms:   {', '.join(arm_names)}")
    if pricing:
        print(f"  Pricing: {pricing.provider} (input={pricing.input_full}/M, "
              f"cache_hit={pricing.input_cache_hit}/M, output={pricing.output}/M)")

    needs_proxy = any(ARMS[a]["proxy_enabled"] for a in arm_names)
    if needs_proxy:
        health = check_proxy_health(args.proxy)
        if health is None:
            print(f"ERROR: Cannot reach proxy at {args.proxy}. Is it running?", file=sys.stderr)
            sys.exit(1)
        print(f"  Proxy health: {health}")
        if health.get("graph") != "connected":
            print("WARNING: Proxy graph not connected -- assembly won't fire")

    if not api_key:
        print("ERROR: Set UPSTREAM_API_KEY in .env or pass --api-key", file=sys.stderr)
        sys.exit(1)
    print(f"  API key: ...{api_key[-8:]}")

    config_overrides = None
    if args.config:
        try:
            config_overrides = json.loads(args.config)
        except json.JSONDecodeError as e:
            print(f"ERROR: Invalid --config JSON: {e}", file=sys.stderr)
            sys.exit(1)

    try:
        verify_arms_runnable(args.proxy, {name: ARMS[name] for name in arm_names})
    except ArmPreflightError as e:
        print(f"ABORTED: {e}", file=sys.stderr)
        sys.exit(1)

    _resolve_output_dir(args, "context_proxy", "proxy")
    if args.experiment:
        try:
            experiment_result = run_experiment(
                experiment_name=args.experiment,
                scenarios=scenarios,
                arms=arm_names,
                budgets=budgets,
                proxy_url=args.proxy,
                direct_url=args.direct,
                model=args.model,
                output_dir=args.output_dir,
                resume=args.resume,
                api_key=api_key,
                max_turns=args.turns,
                pricing=pricing,
                poll_interval_s=args.poll_interval,
                recall_margin=args.recall_margin,
                kill_criterion=args.kill_criterion,
                run_probes=not args.no_probes,
                run_restart=not args.no_restart,
                collapse_abort=not args.no_collapse_abort,
            )
        except (ArmPreflightError, CacheDriftDetected) as e:
            print(f"ABORTED: {e}", file=sys.stderr)
            sys.exit(1)
        experiment_metadata = experiment_result["metadata"]
        _publish_cli_evidence(
            args,
            title=f"Proxy experiment evidence: {args.experiment}",
            product="archolith-context",
            ability="context curation and continuity",
            fixture_or_live_source=str(args.output_dir / "experiments" / args.experiment),
            model_provider=args.model,
            environment_caveats=[
                "Experiment mode writes detailed per-run artifacts under the experiment directory.",
                "Public launch copy requires current tracked launch configuration evidence.",
            ],
            metric_rows=_proxy_metric_rows(experiment_result["runs"]),
            artifact={
                "experiment": args.experiment,
                "scenarios": [s.name for s in scenarios],
                "arms": arm_names,
                "budgets": budgets,
                "output_dir": str(args.output_dir),
                "results_summary": experiment_metadata.get("results_summary", []),
                "recall_gate": experiment_metadata.get("recall_gate"),
                "kill_criterion": experiment_metadata.get("kill_criterion"),
            },
        )
        return

    if config_overrides:
        from .core.api import apply_arm_config
        import httpx
        with httpx.Client() as client:
            apply_arm_config(client, args.proxy, config_overrides)

    all_results = []
    for arm_name in arm_names:
        for scenario in scenarios:
            for budget in budgets:
                print(f"\n{'#'*70}")
                print(f"  Running: {scenario.name} / {arm_name} @ budget={budget or 'default'}")
                print(f"  {scenario.description}")
                print(f"{'#'*70}")

                try:
                    with filter_setting_for_arm(args.proxy, ARMS[arm_name]):
                        data = run_benchmark(
                            scenario, arm_name, args.proxy, args.direct, args.model,
                            budget, args.output_dir, args.resume, api_key=api_key,
                            max_turns=args.turns,
                            run_probes=not args.no_probes,
                            run_restart=not args.no_restart,
                            pricing=pricing,
                            collapse_abort=not args.no_collapse_abort,
                            poll_interval_s=args.poll_interval,
                        )
                except (ArmPreflightError, CacheDriftDetected) as e:
                    print(f"ABORTED: {e}", file=sys.stderr)
                    sys.exit(1)
                print_summary(data)
                save_results(data, args.output_dir)
                all_results.append(data)

    if len(all_results) > 1:
        print_cross_scenario_summary(all_results)

    gate_verdict = _evaluate_configured_recall_gate(all_results, args)
    _print_recall_gate(gate_verdict)

    _publish_cli_evidence(
        args,
        title="Proxy suite evidence",
        product="archolith-context",
        ability="context curation and continuity",
        fixture_or_live_source=str(args.scenario or "scenarios/"),
        model_provider=args.model,
        environment_caveats=[
            "Requires a running archolith-context proxy and upstream provider.",
            "Public launch copy requires current launch config and HEADLINE-NUMBERS.md approval.",
        ],
        metric_rows=_proxy_metric_rows(all_results),
        artifact={"runs": all_results, "recall_gate": gate_verdict},
    )


def _run_filter(args: argparse.Namespace) -> None:
    from .context_proxy.filter import print_filter_summary, run_filter_suite

    corpora_dir = args.corpora
    if not corpora_dir.exists():
        print(f"ERROR: Corpora directory not found: {corpora_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Filter suite: scanning {corpora_dir}")
    _resolve_output_dir(args, "context_proxy", "filter")
    _, data = run_filter_suite(corpora_dir=corpora_dir, output_dir=args.output_dir)
    print_filter_summary(data)

    if args.format == "markdown":
        md_path = args.output_dir / "filter_results.md"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Filter Suite Results\n\n")
            f.write("| Category | Samples | Raw Tokens | Filtered | Savings |\n")
            f.write("|----------|---------|------------|----------|---------|\n")
            for cat in data.get("per_category", []):
                f.write(f"| {cat['category']} | {cat['samples']} | {cat['total_raw_tokens']:,} "
                        f"| {cat['total_filtered_tokens']:,} | {cat['savings_ratio']:.1%} |\n")
            f.write(f"| **Total** | {data['total_samples']} | {data['total_raw_tokens']:,} "
                    f"| {data['total_filtered_tokens']:,} | **{data['aggregate_savings_ratio']:.1%}** |\n")
        print(f"  Markdown report saved to {md_path}")

    _publish_cli_evidence(
        args,
        title="Filter suite evidence",
        product="archolith-filter",
        ability="tool-output compression",
        fixture_or_live_source=str(corpora_dir),
        model_provider="offline archolith-filter corpus",
        environment_caveats=[
            "Corpus provenance must be reviewed before using compression figures in public copy.",
            "Launch copy requires current tracked aggregate evidence.",
        ],
        metric_rows=_filter_metric_rows(data),
        artifact=data,
    )


def _run_stack(args: argparse.Namespace) -> None:
    from .context_proxy.stack import run_stack_suite
    from .core.api import ArmPreflightError

    _validate_recall_gate_args(args)

    if args.list:
        print("Available scenarios:")
        for p in list_scenarios():
            s = Scenario.from_file(p)
            print(f"  {p.name:<25} {s.name:<15} {len(s.turns)} turns  "
                  f"{len(s.fact_probes)} probes  {s.description[:60]}")
        return

    api_key = args.api_key or API_KEY
    if not api_key:
        print("ERROR: Set UPSTREAM_API_KEY in .env or pass --api-key", file=sys.stderr)
        sys.exit(1)

    pricing = _load_pricing(args)

    scenarios: list[Scenario] = []
    if args.all:
        scenarios = [Scenario.from_file(p) for p in list_scenarios()]
    elif args.scenario:
        scenarios = [Scenario.from_file(args.scenario)]
    else:
        print("ERROR: Specify --scenario <file> or --all", file=sys.stderr)
        sys.exit(1)

    health = check_proxy_health(args.proxy)
    if health is None:
        print(f"ERROR: Cannot reach proxy at {args.proxy}. Is it running?", file=sys.stderr)
        sys.exit(1)
    print(f"  Proxy health: {health}")

    print(f"Stack suite: {len(scenarios)} scenario(s) x 4 arms (direct/filter_only/proxy_only/proxy_plus_filter)")
    if pricing:
        print(f"  Pricing: {pricing.provider} (input={pricing.input_full}/M, "
              f"cache_hit={pricing.input_cache_hit}/M, output={pricing.output}/M)")

    _resolve_output_dir(args, "context_proxy", "stack")
    try:
        all_arm_results = run_stack_suite(
            scenarios=scenarios,
            proxy_url=args.proxy,
            direct_url=args.direct,
            model=args.model,
            budget=args.budget,
            output_dir=args.output_dir,
            api_key=api_key,
            max_turns=args.turns,
            run_probes=not args.no_probes,
            run_restart=not args.no_restart,
            pricing=pricing,
            poll_interval_s=args.poll_interval,
        )
    except ArmPreflightError as e:
        print(f"ABORTED: {e}", file=sys.stderr)
        sys.exit(1)

    print_four_way_table(all_arm_results)

    gate_verdict = _evaluate_configured_recall_gate(all_arm_results, args)
    _print_recall_gate(gate_verdict)

    _publish_cli_evidence(
        args,
        title="Stack suite evidence",
        product="archolith-context",
        ability="context curation and tool-output compression",
        fixture_or_live_source=str(args.scenario or "scenarios/"),
        model_provider=args.model,
        environment_caveats=[
            "Requires running proxy/filter stack and upstream provider.",
            "Public launch copy requires current launch config and HEADLINE-NUMBERS.md approval.",
        ],
        metric_rows=_proxy_metric_rows(all_arm_results),
        artifact={"runs": all_arm_results, "recall_gate": gate_verdict},
    )


def _run_audit(args: argparse.Namespace) -> None:
    from .context_proxy.audit import print_audit_summary, run_audit_comparison

    before_path = args.before
    after_path = args.after

    if not before_path.exists():
        print(f"ERROR: Before report not found: {before_path}", file=sys.stderr)
        sys.exit(1)
    if not after_path.exists():
        print(f"ERROR: After report not found: {after_path}", file=sys.stderr)
        sys.exit(1)

    print("Audit suite: comparing before vs after")
    print(f"  Before: {before_path}")
    print(f"  After:  {after_path}")

    _resolve_output_dir(args, "context_proxy", "audit")
    result = run_audit_comparison(before_path, after_path, output_dir=args.output_dir)
    print_audit_summary(result)

    if args.format == "json":
        pass
    elif args.format == "markdown":
        md_path = args.output_dir / "audit_comparison.md"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Audit Comparison: Before vs After\n\n")
            f.write("| Server | Before | After | Change | Pct | Status |\n")
            f.write("|--------|--------|-------|--------|-----|--------|\n")
            for s in result.get("per_server", []):
                f.write(f"| {s['server']} | {s['before_tokens']:,} | {s['after_tokens']:,} "
                        f"| {s['token_change']:+,} | {s['token_change_pct']:+.1f}% | {s['status']} |\n")
            f.write(f"| **Total** | {result['before_total_tokens']:,} | {result['after_total_tokens']:,} "
                    f"| {result['token_reduction']:+,} | {result['token_reduction_pct']:+.1f}% | - |\n")
            f.write(f"\n**Waste reduction:** {result['waste_reduction']:,} tokens "
                    f"({result['waste_reduction_pct']:.1f}%)\n")
        print(f"  Markdown report saved to {md_path}")

    _publish_cli_evidence(
        args,
        title="MCP audit evidence",
        product="archolith-skree",
        ability="MCP token-waste reduction",
        fixture_or_live_source=f"before={before_path}; after={after_path}",
        model_provider="offline audit logs",
        environment_caveats=[
            "Fixture audit numbers are not public launch claims.",
            "Public copy requires real before/after logs from the target environment.",
        ],
        metric_rows=_audit_metric_rows(result),
        artifact=result,
    )


def _run_industry(args: argparse.Namespace) -> None:
    from .core.industry import write_industry_benchmarks
    from .core.rundir import new_run_dir
    from .gates.industry import print_industry_summary, run_industry_suite

    out_dir = args.output_dir or new_run_dir("gates", "industry")
    data = run_industry_suite(
        output_dir=out_dir,
        product=args.product,
        suite=args.benchmark_suite,
        launch_only=args.launch_only,
    )
    print_industry_summary(data)

    if args.out:
        write_industry_benchmarks(
            args.out,
            product=args.product,
            suite=args.benchmark_suite,
            launch_only=args.launch_only,
            output_format=args.format,
        )
        print(f"  Written to {args.out}")
    else:
        suffix = "json" if args.format == "json" else "md"
        default_out = out_dir / f"industry_benchmarks.{suffix}"
        print(f"  Written to {default_out}")

    _publish_cli_evidence(
        args,
        title="Industry benchmark registry evidence",
        product=args.product or "archolith-family",
        ability="launch benchmark coverage",
        fixture_or_live_source=str(out_dir),
        model_provider="offline registry",
        environment_caveats=[
            "Registry evidence documents coverage state; it is not a performance result.",
            "Public copy depends on each benchmark row's launch claim rule.",
        ],
        metric_rows=[
            {
                "product": row.get("product"),
                "suite": row.get("suite"),
                "benchmark": row.get("name"),
                "status": row.get("status"),
            }
            for row in data.get("benchmarks", [])
        ],
        artifact=data,
    )


def _run_phase3_harness(args: argparse.Namespace, adapter) -> None:  # noqa: ANN001
    """Drive the Menhir Phase 3 View-consolidation benchmark (live, black-box, throwaway menhir).

    Not an A/B: posts :TurnEvidence, triggers consolidation, and validates Views / abstentions /
    supersession / idempotence. Requires --menhir-url (throwaway) and --confirm-menhir-reset.
    """
    from .core.targets import assert_not_production
    from .consolidation.phase3.menhir_phase3 import (
        phase3_result_to_dict,
        run_phase3,
        write_phase3_evidence,
    )
    from .consolidation.phase3.phase3_scenarios import (
        run_scenario_suite,
        scenario_result_to_dict,
        suite_verdict,
    )
    from .core.ingest_manifest import IngestLedger
    from .harness import Phase3MenhirClient

    if not args.menhir_url:
        print("ERROR: menhir-phase3 needs --menhir-url (a throwaway menhir instance)", file=sys.stderr)
        sys.exit(1)
    assert_not_production(args.menhir_url)
    if not args.confirm_menhir_reset:
        print("ERROR: menhir-phase3 writes to and tears down a throwaway namespace; "
              "pass --confirm-menhir-reset", file=sys.stderr)
        sys.exit(1)
    print(f"Harness: {adapter.name} — live Phase 3 consolidation against {args.menhir_url}")
    # Menhir's bearer (agent tier) is NOT the upstream LLM key. Prefer the menhir key envs so the
    # run works against an auth-enabled instance; fall back to API_KEY (empty => auth-disabled OK).
    menhir_key = os.getenv("MENHIR_AGENT_KEY") or os.getenv("MENHIR_API_KEY") or API_KEY
    print(f"  auth: {'bearer set' if menhir_key else 'no key (expects an auth-disabled instance)'}")
    client = Phase3MenhirClient(args.menhir_url, api_key=menhir_key)
    source_label = args.menhir_url
    out_path = _harness_out_path(args, adapter)
    served_prov = _served_provenance_for(args)
    ledger = IngestLedger()
    inputs = {"benchmark_id": adapter.benchmark_id, "menhir_url": source_label}
    completed = False
    try:
        result = run_phase3(
            client,
            cases=adapter.cases(),
            k=3,
            reset_confirmed=args.confirm_menhir_reset,
            menhir_url=source_label,
            # Phase 3 runs the consolidation LLM SERVER-SIDE (menhir's personal-memory model);
            # the harness --model (an upstream chat model) is not the model under test here.
            model="menhir-personal-memory (server-side)",
            ledger=ledger,
        )
        # Expanded consumer scenarios (ambiguous/negative correction, currency SUM, count-vs-spend,
        # multi-namespace). Gate scenarios fold into the exit code; characterization ones do not.
        scenario_results = run_scenario_suite(
            client, base_namespace=f"phase3-scn-{result.namespace[-8:]}", k=3, ledger=ledger,
        )
        completed = True
    finally:
        client.close()
        if not completed and ledger.written:  # a run that raised after it started ingesting
            _write_run_ingest_manifest(out_path, kind="phase3-harness", graph=ledger.graph(),
                                       menhir=served_prov, inputs=inputs, status="failed")

    print(f"\n{adapter.name}: verdict={'PASS' if result.verdict else 'FAIL'}  "
          f"namespace={result.namespace}")
    for cr in result.cases:
        tail = f" — {cr.notes}" if cr.notes else ""
        print(f"  [{'PASS' if cr.passed else 'FAIL'}] {cr.case_id} ({cr.kind}){tail}")
    m = result.metrics
    print(f"  views_current={m['views_current']} superseded={m['views_superseded']} "
          f"abstentions={m['abstentions']} supersessions={m['supersessions_applied']} "
          f"wrong_view_writes={m['wrong_view_writes']} silent_abstentions={m['silent_abstentions']} "
          f"duplicate_writes={m['duplicate_writes_on_rerun']}")

    scenarios_gate_pass = suite_verdict(scenario_results)
    print(f"\n  scenario suite ({len(scenario_results)}): "
          f"gate={'PASS' if scenarios_gate_pass else 'FAIL'}")
    for sr in scenario_results:
        tag = "gate" if sr.gate else "characterization"
        status = "PASS" if sr.passed else ("FAIL" if sr.gate else "DIVERGES")
        print(f"  [{status}] {sr.scenario_id} ({tag}) — {sr.description}")
        for ar in sr.assertions:
            if not ar.passed:
                print(f"        - {ar.label}: {ar.detail}")

    scenario_suite_data = {
        "gate_passed": scenarios_gate_pass,
        "scenarios": [scenario_result_to_dict(sr) for sr in scenario_results],
    }
    write_phase3_evidence(result, out_path, output_format=args.format,
                          scenario_suite=scenario_suite_data)
    _stamp_served_provenance(out_path, served_prov, args.format)
    print(f"  Evidence written to {out_path}")
    _write_run_ingest_manifest(
        out_path, kind="phase3-harness", graph=ledger.graph(),
        menhir=served_prov,
        inputs={**inputs, "cases": len(result.cases), "scenarios": len(scenario_results)},
        outputs={"verdict": bool(result.verdict), "evidence": str(out_path)},
    )

    result_data = phase3_result_to_dict(result, scenario_suite_data)
    result_data["menhir_provenance"] = served_prov
    _publish_cli_evidence(
        args,
        title=f"Harness evidence: {adapter.name}",
        product="menhir",
        ability="Phase 3 personal-memory View consolidation",
        fixture_or_live_source=source_label,
        model_provider=args.model,
        environment_caveats=[
            "Phase 3 is a live black-box integration test against a throwaway menhir + Neo4j.",
            "The producer (host lifecycle triage) is frozen; fixtures encode its verdicts.",
            "Characterization scenarios document current behavior and do not gate.",
            "Public launch copy requires current tracked launch evidence.",
        ],
        metric_rows=[
            {"metric": key, "value": value}
            for key, value in m.items()
            if not isinstance(value, (list, dict))
        ],
        artifact=result_data,
        menhir_provenance=served_prov,
    )

    if not result.verdict or not scenarios_gate_pass:
        sys.exit(1)


def _run_scalar_state_harness(args: argparse.Namespace, adapter) -> None:  # noqa: ANN001
    """Drive the Menhir ScalarStateView e2e benchmark (live, throwaway menhir + scalar scheduler ON).

    Ingests known typed-scalar episodes over HTTP, waits for the BACKGROUND consolidation scheduler
    to materialize `scalar_state` Views, and verifies invariants over bolt (shadow Views are not
    recall-visible). Requires --menhir-url (throwaway, scheduler on) + --neo4j-uri (same throwaway
    Neo4j) + --confirm-menhir-reset. See benchmarks/RUNBOOK-scalar-state-e2e.md for the launch profile.
    """
    from .core.targets import assert_not_production
    from .harness import HttpMenhirClient
    from .structured_state.scalar_state_view.menhir_scalar_state import (
        SCALAR_FIXTURE_SETS,
        run_scalar_state,
        scalar_state_result_to_dict,
        write_scalar_state_evidence,
    )
    from .structured_state.scalar_state_view.scalar_bolt import ScalarBoltReader
    from .core.ingest_manifest import IngestLedger

    fixture_name = getattr(args, "scalar_fixture", "default")
    cases = SCALAR_FIXTURE_SETS[fixture_name]()

    if not args.menhir_url:
        print("ERROR: menhir-scalar-state needs --menhir-url (a throwaway menhir with the scalar "
              "scheduler ON)", file=sys.stderr)
        sys.exit(1)
    assert_not_production(args.menhir_url)
    if not args.confirm_menhir_reset:
        print("ERROR: menhir-scalar-state writes to and tears down a throwaway namespace; "
              "pass --confirm-menhir-reset", file=sys.stderr)
        sys.exit(1)
    print(f"Harness: {adapter.name} — live scalar-state e2e against {args.menhir_url}")
    # A throwaway scalar-state menhir is keyless (or uses a real MENHIR_*_KEY). Do NOT fall back
    # to API_KEY here: that is the upstream LLM proxy key (UPSTREAM_API_KEY), never a menhir
    # bearer, so sending it makes a keyless throwaway reject the ingest with 401.
    menhir_key = os.getenv("MENHIR_AGENT_KEY") or os.getenv("MENHIR_API_KEY") or ""
    print(f"  auth: {'bearer set' if menhir_key else 'no key (expects an auth-disabled instance)'}")
    print(f"  bolt: {args.neo4j_uri} (throwaway; refuses prod port 7687)")
    client = HttpMenhirClient(args.menhir_url, api_key=menhir_key)
    # ScalarBoltReader.__post_init__ refuses a prod-looking bolt URI before connecting.
    bolt = ScalarBoltReader(
        args.neo4j_uri, user=args.neo4j_user, password=args.neo4j_password
    )
    source_label = args.menhir_url
    neo4j_label = args.neo4j_uri
    out_path = _harness_out_path(args, adapter)
    served_prov = _served_provenance_for(args)
    ledger = IngestLedger()
    inputs = {"benchmark_id": adapter.benchmark_id, "menhir_url": source_label,
              "neo4j_uri": neo4j_label, "fixture": fixture_name, "cases": len(cases)}
    completed = False

    try:
        print(f"  fixture: {fixture_name} ({len(cases)} cases)")
        result = run_scalar_state(
            client,
            bolt,
            cases=cases,
            reset_confirmed=True,
            cleanup=not getattr(args, "scalar_no_cleanup", False),
            max_wait_s=args.scalar_max_wait_s,
            poll_interval_s=3.0,
            menhir_url=source_label,
            neo4j_uri=neo4j_label,
            # Perception runs the consolidation LLM SERVER-SIDE (menhir's personal-memory model);
            # the harness --model is not the model under test here.
            model="menhir-personal-memory (server-side)",
            ledger=ledger,
        )
        completed = True
    finally:
        client.close()
        bolt.close()
        if not completed and ledger.written:  # a run that raised after it started ingesting
            _write_run_ingest_manifest(out_path, kind="scalar-state-harness", graph=ledger.graph(),
                                       menhir=served_prov, inputs=inputs, status="failed")

    print(f"\n{adapter.name}: verdict={'PASS' if result.verdict else 'FAIL'}  "
          f"namespace={result.namespace}")
    for cr in result.cases:
        status = "MATCH" if cr.matched else ("MISS" if cr.outcome == "view" else "FAIL")
        tail = f" — {cr.notes}" if cr.notes else ""
        print(f"  [{status}] {cr.case_id} ({cr.outcome}){tail}")
    inv = result.invariants
    m = result.metrics
    print(f"  views_current={inv['views_current']} assertions={inv['assertions_current']} "
          f"dup_keys={inv['duplicate_current_keys']} dup_slots={inv['duplicate_slots']} "
          f"non_agent_tiers={inv['non_agent_tiers'] or 'none'} default_leak={inv['default_silo_leak']}")
    print(f"  view_slots_committed={m['view_slots_committed']}/{m['expected_view_slots']} "
          f"advisories_pending={m['advisories_pending']} controls_clean={m['controls_clean']} "
          f"waited_s={m['waited_s']}")
    for w in result.warnings:
        print(f"  ! {w}")

    write_scalar_state_evidence(result, out_path, output_format=args.format)
    _stamp_served_provenance(out_path, served_prov, args.format)
    print(f"  Evidence written to {out_path}")
    _write_run_ingest_manifest(
        out_path, kind="scalar-state-harness", graph=ledger.graph(),
        menhir=served_prov, inputs=inputs,
        outputs={"verdict": bool(result.verdict), "evidence": str(out_path)},
    )

    result_data = scalar_state_result_to_dict(result)
    result_data["menhir_provenance"] = served_prov
    _publish_cli_evidence(
        args,
        title=f"Harness evidence: {adapter.name}",
        product="menhir",
        ability="ScalarStateView typed-scalar personal-memory consolidation",
        fixture_or_live_source=source_label,
        model_provider=args.model,
        environment_caveats=[
            "ScalarStateView is a live e2e integration test against a throwaway menhir + Neo4j; "
            "perception is LLM-driven and stochastic, so the verdict gates on structural invariants, "
            "not exact values.",
            "Shadow build: scalar_state Views are not recall-visible and are verified over bolt.",
            "Requires the throwaway menhir launched with the scalar scheduler ON "
            "(MENHIR_BENCHMARK_MODE=0, CONSOLIDATION_ENABLED=1, SCALAR_STATE_ENABLED=1).",
            "Public launch copy requires current tracked launch evidence.",
        ],
        metric_rows=[
            {"metric": key, "value": value}
            for key, value in {**inv, **m}.items()
            if not isinstance(value, (list, dict))
        ],
        artifact=result_data,
        menhir_provenance=served_prov,
    )

    if not result.verdict:
        sys.exit(1)


def _run_harness(args: argparse.Namespace) -> None:
    from .core.targets import assert_not_production
    from .consolidation.phase3.menhir_phase3 import is_phase3
    from .structured_state.scalar_state_view.menhir_scalar_state import is_scalar_state
    from .harness import (
        ADAPTERS,
        DEFAULT_MEMORY_ARMS,
        HttpMenhirClient,
        LLMJudgeScorer,
        MemoryCheckpoint,
        UnofficialJudgeScorer,
        ab_result_to_dict,
        get_adapter,
        is_external,
        is_memory,
        run_ab,
        run_external_ab,
        run_memory_ab,
        write_harness_evidence,
    )

    if args.list_adapters:
        print("Available harness adapters:")
        for bid, adapter in sorted(ADAPTERS.items()):
            if is_phase3(adapter):
                kind = "phase3"
            elif is_scalar_state(adapter):
                kind = "scalar-state"
            elif is_memory(adapter):
                kind = "memory"
            elif is_external(adapter):
                kind = "external-cli"
            else:
                kind = "in-process"
            print(f"  {bid}  ({adapter.name}) [{kind}]")
        return

    if not args.benchmark_id:
        print("ERROR: benchmark_id is required (or use --list)", file=sys.stderr)
        sys.exit(1)

    try:
        adapter = get_adapter(args.benchmark_id)
    except KeyError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # Menhir benchmarks run against a live Menhir only; there is no offline stand-in.
    if args.offline_fixture is not None and (is_memory(adapter) or is_phase3(adapter) or is_scalar_state(adapter)):
        print(f"ERROR: {adapter.name} runs against a live Menhir; --offline-fixture is not supported "
              "(pass --menhir-url)", file=sys.stderr)
        sys.exit(1)

    if is_phase3(adapter):
        _run_phase3_harness(args, adapter)
        return

    if is_scalar_state(adapter):
        _run_scalar_state_harness(args, adapter)
        return

    arms = [a.strip() for a in (args.arms or _PROXY_DEFAULT_ARMS).split(",") if a.strip()]
    offline = args.offline_fixture is not None
    if offline:
        print(f"Harness: {adapter.name} (sample fixture {args.offline_fixture})")
    else:
        print(f"Harness: {adapter.name} — running official A/B (arms: {', '.join(arms)})")

    if is_memory(adapter):
        mem_arms = list(DEFAULT_MEMORY_ARMS) if args.arms is None else arms
        if not args.menhir_url:
            print("ERROR: memory benchmarks need --menhir-url (a throwaway menhir instance)",
                  file=sys.stderr)
            sys.exit(1)
        assert_not_production(args.menhir_url)
        menhir_key = _resolve_menhir_bearer_key()
        print(f"  auth: {'bearer set' if menhir_key else 'no key (expects an auth-disabled instance)'}")
        client = HttpMenhirClient(
            args.menhir_url, api_key=menhir_key, drill_down=getattr(args, "drill_down", False),
            counted_authority_only=getattr(args, "counted_authority_only", False),
            source_memories=getattr(args, "source_memories", False),
            recall_trace=getattr(args, "recall_trace", False),
        )
        send_fn = send_chat
        checkpoint = None
        if getattr(args, "resume", False):
            ckpt_path = _memory_checkpoint_path(args, adapter, _resolve_output_dir(args, *_adapter_area(adapter)))
            checkpoint = MemoryCheckpoint(ckpt_path)
            done = checkpoint.done_count()
            print(f"  [resume] checkpoint {ckpt_path} ({done} item-results already recorded)")
        _require_recall_check(args, adapter, mem_arms, checkpoint)
        score_fn = None
        unofficial_score_fn = None
        if getattr(args, "scorer", "containment") == "llm-judge":
            judge_key = args.judge_api_key or os.getenv("OPENAI_API_KEY", "")
            if not judge_key:
                print("ERROR: --scorer llm-judge needs an API key (--judge-api-key or OPENAI_API_KEY)", file=sys.stderr)
                sys.exit(1)
            judge_base_url = args.judge_url or os.getenv("UPSTREAM_BASE_URL") or "https://api.openai.com/v1"
            score_fn = LLMJudgeScorer(
                base_url=judge_base_url,
                api_key=judge_key,
                model=args.judge_model,
            )
            print(f"  [scorer] llm-judge model={args.judge_model} (LongMemEval-comparable)")
            if (
                adapter.benchmark_id == "longmemeval-menhir"
                and not getattr(args, "no_unofficial_judge", False)
            ):
                unofficial_score_fn = UnofficialJudgeScorer(
                    base_url=judge_base_url,
                    api_key=judge_key,
                    model=args.judge_model,
                )
                print("  [scorer] unofficial substance judge on official-wrong items (reported separately)")
        from .core.ingest_manifest import IngestLedger

        # Recall-only reads a pre-built graph and ingests nothing, so it records no manifest.
        ledger = None if getattr(args, "recall_only", False) else IngestLedger()
        mem_out_path = _harness_out_path(args, adapter)
        served_prov = _served_provenance_for(args)
        mem_inputs = {
            "benchmark_id": adapter.benchmark_id, "menhir_url": args.menhir_url,
            "subset": args.subset, "limit": args.limit, "model": args.model,
            "arms": list(mem_arms),
            "namespace_template": getattr(args, "namespace_template", "lme-{question_id}"),
            "resume": bool(getattr(args, "resume", False)),
            "record_turn_evidence": not getattr(args, "no_record_turn_evidence", False),
        }
        completed = False
        try:
            ab = run_memory_ab(
                adapter,
                arms=mem_arms,
                subset=args.subset,
                limit=args.limit,
                model=args.model,
                client=client,
                send_fn=send_fn,
                recall_limit=args.recall_limit,
                # Mode B answers the question directly from recalled memory; the answer
                # model talks straight to the upstream, NOT the archolith-context proxy
                # (which need not be running for memory benchmarks). Default chat_base_url
                # is PROXY_URL, which would send every answer call to a dead port.
                chat_base_url=DIRECT_URL,
                api_key=API_KEY,
                reset_confirmed=args.confirm_menhir_reset,
                dry_run_reset=args.dry_run_menhir_reset,
                recall_only=getattr(args, "recall_only", False),
                namespace_template=getattr(args, "namespace_template", "lme-{question_id}"),
                checkpoint=checkpoint,
                score_fn=score_fn,
                record_turn_evidence=not getattr(args, "no_record_turn_evidence", False),
                drill_down=getattr(args, "drill_down", False),
                unofficial_score_fn=unofficial_score_fn,
                ledger=ledger,
            )
            completed = True
        finally:
            if ledger is not None and ledger.written and not completed:
                _write_run_ingest_manifest(mem_out_path, kind="memory-harness", graph=ledger.graph(),
                                           menhir=served_prov, inputs=mem_inputs, status="failed")
    elif is_external(adapter):
        results_fixtures = (
            {arm: args.offline_fixture for arm in arms} if offline else None
        )
        ab = run_external_ab(
            adapter,
            arms=arms,
            subset=args.subset,
            limit=args.limit,
            model=args.model,
            configure_proxy=not offline,
            results_fixtures=results_fixtures,
        )
    else:
        # Resolve the run dir first: a bad or taken --run-id must fail before the run, not after it.
        _harness_out_path(args, adapter)
        ab = run_ab(
            adapter,
            arms=arms,
            subset=args.subset,
            limit=args.limit,
            model=args.model,
            send_fn=send_chat,
            fixture_path=args.offline_fixture,
        )

    print(f"\n{adapter.name} A/B ({ab.model}):")
    for arm, r in ab.arms.items():
        print(f"  {arm}: score={r.score:.3f} n={r.n} "
              f"in={r.input_tokens:,} out={r.output_tokens:,} cost=${r.cost_usd:.6f}")
        if getattr(r, "unofficial_n", 0) > 0:
            print(f"  {arm}: unofficial score={r.unofficial_score:.3f} (n={r.unofficial_n})")
    for arm, d in ab.deltas.items():
        print(f"  delta {arm}: score {d['score_delta']:+.3f}, "
              f"input reduction {d['input_token_reduction_pct']:+.1f}%, "
              f"cost reduction {d['cost_reduction_pct']:+.1f}%")

    out_path = _harness_out_path(args, adapter)
    write_harness_evidence(ab, out_path, output_format=args.format)
    if not is_memory(adapter):
        served_prov = None
        ledger = None
    if served_prov is not None:
        _stamp_served_provenance(out_path, served_prov, args.format)
    print(f"  Evidence written to {out_path}")
    if ledger is not None:
        _write_run_ingest_manifest(
            out_path, kind="memory-harness", graph=ledger.graph(),
            menhir=served_prov, inputs=mem_inputs,
            outputs={"items_by_arm": {arm: r.n for arm, r in ab.arms.items()},
                     "evidence": str(out_path)},
        )
    ab_data = ab_result_to_dict(ab)
    if served_prov is not None:
        ab_data["menhir_provenance"] = served_prov
    _publish_cli_evidence(
        args,
        title=f"Harness evidence: {adapter.name}",
        product="menhir" if is_memory(adapter) else "archolith-family",
        ability="persistent memory QA" if is_memory(adapter) else "external benchmark A/B",
        fixture_or_live_source=str(args.offline_fixture) if offline else args.menhir_url or "official benchmark source",
        model_provider=args.model,
        environment_caveats=[
            "Fixture samples are a small slice of the dataset, not the full benchmark.",
            "External benchmark results are middleware deltas, not standalone model scores.",
            "Public launch copy requires current tracked launch evidence.",
        ],
        metric_rows=_harness_metric_rows(ab_data),
        artifact=ab_data,
        menhir_provenance=served_prov,
    )


def _run_dashboard(args: argparse.Namespace) -> None:
    from .dashboard import run_dashboard, serve_dashboard

    try:
        if args.serve:
            scalar_reader = None
            if args.scalar_neo4j_uri:
                if not args.scalar_neo4j_password:
                    print(
                        "ERROR: --scalar-neo4j-uri needs --scalar-neo4j-password "
                        "(prefer LME_DASHBOARD_NEO4J_PASSWORD)",
                        file=sys.stderr,
                    )
                    raise SystemExit(2)
                from .structured_state.scalar_state_view.scalar_viewer import ScalarTaskReader

                scalar_reader = ScalarTaskReader(
                    neo4j_uri=args.scalar_neo4j_uri,
                    neo4j_user=args.scalar_neo4j_user,
                    neo4j_password=args.scalar_neo4j_password,
                    telemetry_db=args.scalar_telemetry_db,
                )
            serve_dashboard(
                args.results_dir,
                menhir_url=args.menhir_url,
                host=args.host,
                port=args.port,
                total_items=args.total_items,
                refresh_s=int(args.interval),
                items_n=args.items,
                active_within_s=(args.active_within or None),
                scalar_reader=scalar_reader,
                scalar_default_namespace=args.scalar_task,
            )
        else:
            run_dashboard(
                args.results_dir,
                menhir_url=args.menhir_url,
                interval=args.interval,
                once=args.once,
                total_items=args.total_items,
                active_within_s=(args.active_within or None),
            )
    except KeyboardInterrupt:
        print("\n(dashboard stopped)")


def _run_extraction_bench(args: argparse.Namespace) -> None:
    from .extraction_sim import default_targets, render_results, simulate_model

    targets = default_targets(full=args.all)
    if args.targets_file:
        extra = json.loads(Path(args.targets_file).read_text(encoding="utf-8"))
        for t in extra:
            key = os.getenv(t.get("api_key_env", "")) if t.get("api_key_env") else t.get("api_key")
            if key:
                targets.append({"label": t["label"], "base_url": t["base_url"], "api_key": key, "model": t["model"]})
    if args.exclude:
        pats = [p.strip().lower() for p in args.exclude.split(",") if p.strip()]
        targets = [t for t in targets if not any(p in (t["label"] + t["model"]).lower() for p in pats)]
    if not targets:
        print("ERROR: no targets with available keys. Set OPENAI_API_KEY / GROQ_API_KEY / GEMINI_API_KEY / "
              "CEREBRAS_API_KEY (fast providers auto-enable when their key is present).", file=sys.stderr)
        sys.exit(1)

    print(f"Simulating backend extraction over {len(targets)} model(s), repeats={args.repeats} "
          f"(~{3 * 5 * args.repeats} calls each)...")
    results = []
    for t in targets:
        print(f"  probing {t['label']} ...", flush=True)
        results.append(simulate_model(t["label"], t["base_url"], t["api_key"], t["model"], repeats=args.repeats))

    report = render_results(results)
    print("\n" + report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report + "\n", encoding="utf-8")
        print(f"\nEvidence written to {args.out}")
    _publish_cli_evidence(
        args,
        title="Extraction model prototype evidence (bench copy of the pipeline, not Menhir)",
        product="archolith-bench prototype",
        ability="extraction model shortlisting",
        fixture_or_live_source="built-in extraction corpus",
        model_provider="provider API targets",
        environment_caveats=[
            "Requires provider API keys and current provider availability.",
            "Provider/model recommendations require fresh tracked evidence before public copy.",
        ],
        metric_rows=[
            {
                "model": r.label,
                "mode": r.mode,
                "episodes_per_s": r.throughput_eps,
                "call_p50_s": r.call_p50,
                "call_p95_s": r.call_p95,
                "valid_json_rate": r.valid_json_rate,
                "entity_recall": r.mean_entity_recall,
                "fact_recall": r.mean_fact_recall,
                "cost_per_1k_episodes": r.cost_per_1k_episodes(),
                "error": r.error,
            }
            for r in results
        ],
        artifact={
            "report": report,
            "results": [
                {
                    "label": r.label,
                    "model": r.model,
                    "mode": r.mode,
                    "base_url": r.base_url,
                    "episodes": r.episodes,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "cached_input_tokens": r.cached_input_tokens,
                    "wall_clock_s": r.wall_clock_s,
                    "rate_limit_hits": r.rate_limit_hits,
                    "rate_limit_wait_s": r.rate_limit_wait_s,
                    "error": r.error,
                    "last_call_error": r.last_call_error,
                }
                for r in results
            ],
        },
    )


def _run_ports(args: argparse.Namespace) -> None:
    from .procindex import discover, filter_relevant, render

    entries = discover()
    if args.as_json:
        rows = filter_relevant(entries, show_all=args.show_all)
        print(json.dumps([{"port": e.port, "pid": e.pid, "label": e.label, "cmd": e.cmd} for e in rows], indent=2))
    else:
        print(render(entries, show_all=args.show_all))




def _resolve_output_dir(args: argparse.Namespace, area: str, benchmark: str) -> Path:
    """--output-dir as given; otherwise a run dir under results/<area>/<benchmark>/ (layout rule 6).

    --run-id names the run dir: with --resume it must already exist, without --resume it
    must not. --resume without --run-id fails and names the newest run dir rather than
    guessing which one to continue. The result is stored back on args.output_dir, so a
    second call returns the same dir.
    """
    from .core.rundir import benchmark_results_root, latest_run_dir, new_run_dir

    if args.output_dir is not None:
        return args.output_dir
    run_id = getattr(args, "run_id", None)
    resume = getattr(args, "resume", False)
    parent = benchmark_results_root(area, benchmark)
    if run_id is not None:
        if not _RUN_ID_RE.fullmatch(run_id):
            print(f"ERROR: --run-id must match {_RUN_ID_RE.pattern}: {run_id!r}", file=sys.stderr)
            sys.exit(2)
        path = parent / run_id
        if resume and not path.is_dir():
            print(f"ERROR: --resume: no run dir {path}", file=sys.stderr)
            sys.exit(2)
        if not resume:
            try:
                path.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                print(f"ERROR: {path} already exists; pass --resume to continue it or pick another "
                      "--run-id", file=sys.stderr)
                sys.exit(2)
    elif resume:
        newest = latest_run_dir(parent)
        hint = f" (newest: --run-id {newest.name})" if newest else f" (no run dirs under {parent})"
        print(f"ERROR: --resume needs --run-id or an explicit --output-dir{hint}", file=sys.stderr)
        sys.exit(2)
    else:
        path = new_run_dir(area, benchmark)
    args.output_dir = path
    return path


def _adapter_area(adapter) -> tuple[str, str]:  # noqa: ANN001
    """(area, benchmark) from the adapter's module, archolith_bench.<area>.<benchmark>...."""
    cls = adapter if isinstance(adapter, type) else type(adapter)
    parts = cls.__module__.split(".")
    return parts[1], parts[2]


def _resolve_default_out(args: argparse.Namespace) -> None:
    """No --out given: write into a fresh results/<area>/<benchmark>/<run_id>/ (layout rule 6).

    Called just before the write, so a run that fails earlier leaves no empty run dir.
    """
    from .core.rundir import new_run_dir

    if args.out is None:
        area, benchmark, filename = args.results_target
        args.out = new_run_dir(area, benchmark) / filename


def _run_menhir(args: argparse.Namespace, *, harness_defaults: argparse.Namespace) -> None:
    from .core.capabilities import render_capabilities_markdown
    from .core.rundir import new_run_dir
    from .core.targets import assert_not_production
    from . import menhir_ladders as menhir_suite

    cmd = getattr(args, "menhir_command", None)
    if not cmd:
        print("ERROR: specify a menhir command (use `archolith-bench menhir --help`)", file=sys.stderr)
        sys.exit(1)

    if cmd == "list":
        print(render_capabilities_markdown(product="menhir"))
        return
    if cmd == "smoke":
        output_dir = args.output_dir or new_run_dir("smoke", "menhir", check_package=False)
        menhir_suite.run_smoke(output_dir, publish_dir=args.publish_dir)
        return
    if cmd == "bootstrap-hygiene":
        if not args.menhir_url:
            print("ERROR: bootstrap-hygiene runs against a live Menhir and requires --menhir-url",
                  file=sys.stderr)
            sys.exit(1)
        assert_not_production(args.menhir_url)
        if not args.confirm_menhir_reset:
            print(
                "ERROR: live bootstrap-hygiene requires --confirm-menhir-reset",
                file=sys.stderr,
            )
            sys.exit(1)
        from .core.ingest_manifest import IngestLedger

        ledger = IngestLedger()
        served_prov = _served_provenance_for(args)
        completed = False
        try:
            artifact = menhir_suite.run_bootstrap_hygiene(
                args.fixture,
                menhir_url=args.menhir_url,
                api_key=_resolve_menhir_bearer_key(),
                ledger=ledger,
            )
            completed = True
        finally:
            if not completed and ledger.written:
                _resolve_default_out(args)
                _write_run_ingest_manifest(
                    args.out, kind="bootstrap-hygiene", graph=ledger.graph(), menhir=served_prov,
                    inputs={"menhir_url": args.menhir_url,
                            "fixture": str(args.fixture) if args.fixture else None},
                    status="failed",
                )
        artifact["menhir_provenance"] = served_prov
        menhir_suite.print_summary(cmd, artifact)
        _resolve_default_out(args)
        menhir_suite.write_json_artifact(artifact, args.out)
        print(f"\nwrote artifact: {args.out}")
        _write_run_ingest_manifest(
            args.out, kind="bootstrap-hygiene", graph=ledger.graph(),
            menhir=served_prov,
            inputs={"menhir_url": args.menhir_url, "fixture": artifact.get("fixture")},
            outputs={"passed": bool(artifact.get("passed")), "artifact": str(args.out)},
        )
        if not artifact.get("passed"):
            sys.exit(2)
        return
    if cmd == "longmemeval":
        # Start from the harness parser's defaults so options added to `harness` later
        # are never missing here (#111). arms=None selects the memory adapter's defaults.
        harness_args = argparse.Namespace(**vars(harness_defaults))
        vars(harness_args).update(
            benchmark_id="longmemeval-menhir",
            list_adapters=False,
            arms=None,
            subset=args.subset,
            limit=args.limit,
            model=args.model,
            offline_fixture=None,
            menhir_url=args.menhir_url,
            resume=False,
            scorer="containment",
            judge_model="gpt-6-luna",
            judge_url=None,
            judge_api_key=None,
            confirm_menhir_reset=False,
            dry_run_menhir_reset=False,
            recall_only=True,
            namespace_template="lme-{question_id}",
            format=args.format,
            output_dir=args.output_dir,
            out=args.out,
            publish_evidence=args.publish_evidence,
            public_copy=args.public_copy,
            command_text=getattr(args, "command_text", "archolith-bench menhir longmemeval"),
        )
        _run_harness(harness_args)
        return

    runners = {
        "r2-facet": ("Menhir R2 facet retrieval", "facet retrieval", menhir_suite.run_r2_facet),
        "r3-belief": ("Menhir R3 belief/currentness", "belief/currentness", menhir_suite.run_r3_belief),
        "oracle": ("Menhir oracle combiner", "oracle combiner", menhir_suite.run_oracle),
        "intent": ("Menhir intent routing", "intent-aware retrieval", menhir_suite.run_intent),
        "l4-artifacts": ("Menhir L4 institutional artifacts", "institutional artifact memory",
                         menhir_suite.run_l4_artifacts),
        "r5-structure-temporal": ("Menhir R5 structure-temporal", "structure-temporal blast radius",
                                  menhir_suite.run_r5_structure_temporal),
    }
    if cmd not in runners:
        print(f"ERROR: unknown menhir command: {cmd}", file=sys.stderr)
        sys.exit(1)

    title, ability, runner = runners[cmd]
    fixture = Path(args.fixture) if getattr(args, "fixture", None) else None
    kwargs: dict[str, object] = {}
    if cmd == "r2-facet":
        kwargs["no_traces"] = args.no_traces
        kwargs["facet_scope"] = args.facet_scope
    elif cmd == "oracle":
        kwargs["no_traces"] = args.no_traces
    elif cmd == "r5-structure-temporal":
        kwargs["k"] = args.k
    elif cmd == "l4-artifacts":
        neo4j_uri = args.neo4j_uri or os.environ.get("BENCH_L4_NEO4J_URI")
        neo4j_password = args.neo4j_password or os.environ.get("BENCH_L4_NEO4J_PASSWORD")
        if not neo4j_uri or not neo4j_password:
            print("ERROR: l4-artifacts runs against a live throwaway Neo4j (there is no offline mode); "
                  "pass --neo4j-uri and --neo4j-password (or BENCH_L4_NEO4J_URI / BENCH_L4_NEO4J_PASSWORD)",
                  file=sys.stderr)
            sys.exit(1)
        assert_not_production(neo4j_uri)
        if not args.confirm_menhir_reset:
            print("ERROR: l4-artifacts requires --confirm-menhir-reset", file=sys.stderr)
            sys.exit(1)
        kwargs["neo4j_uri"] = neo4j_uri
        kwargs["neo4j_password"] = neo4j_password
        kwargs["neo4j_user"] = args.neo4j_user or os.environ.get("BENCH_L4_NEO4J_USER", "neo4j")

    artifact = runner(fixture, **kwargs)
    menhir_suite.print_summary(cmd, artifact)
    _resolve_default_out(args)
    menhir_suite.write_json_artifact(artifact, args.out)
    print(f"\nwrote artifact: {args.out}")

    if args.publish_evidence:
        path = menhir_suite.publish_menhir_evidence(
            title=title,
            command=getattr(args, "command_text", f"archolith-bench menhir {cmd}"),
            ability=ability,
            fixture_or_live_source=str(fixture or artifact.get("fixture", "default fixture")),
            artifact=artifact,
            out_path=args.publish_evidence,
            public_copy_allowed=args.public_copy,
        )
        print(f"published evidence: {path}")


def _run_report(args: argparse.Namespace) -> None:
    from .core.report import write_benchmarks_md

    results_dir = args.results_dir
    out_path = args.out

    print(f"Generating BENCHMARKS.md from {results_dir}")
    write_benchmarks_md(results_dir, out_path)
    print(f"  Written to {out_path}")


if __name__ == "__main__":
    main()
