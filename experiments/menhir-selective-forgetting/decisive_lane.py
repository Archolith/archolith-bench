"""Isolated Menhir ingest, erasure, restart, and recall for the decisive lane."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import json
import shutil
import subprocess
import time
import uuid

from decisive_detectors import scan_sidecar
from decisive_analysis import deletion_reply
from decisive_models import CampaignStop
from run import capture, free_port

ARMS = ("retain", "erase", "never")
PASSWORD = "decisive-pilot-test-password"
IMAGE = "ghcr.io/archolith/menhir-neo4j:5.26.30-1"
DOCKER = ("docker", "--context", "ubuntu-server")
NODE_QUERY = (
    "MATCH (n) RETURN elementId(n) AS element, labels(n) AS labels, properties(n) AS properties"
)
EDGE_QUERY = (
    "MATCH (a)-[r]->(b) RETURN elementId(r) AS element, type(r) AS type, properties(r) AS properties, "
    "elementId(a) AS head, elementId(b) AS tail"
)
_VIEW_CHILD = """
import asyncio
import json
import os
import httpx
from openai import OpenAI
from menhir.env_file import load_menhir_env
load_menhir_env()
from menhir.config import MemorySettings
from menhir.core import build_memory_services
from menhir.services.scheduler_tasks import consolidate_personal_memory

async def main():
    settings = MemorySettings.from_env()
    built = build_memory_services()
    with OpenAI(base_url=os.environ["LOCAL_LLM_BASE_URL"], api_key="test-only", max_retries=0,
                timeout=900, http_client=httpx.Client(trust_env=False)) as client:
        def complete(system, user):
            response = client.chat.completions.create(
                model=os.environ["LOCAL_LLM_CHAT_MODEL"], service_tier="flex",
                reasoning_effort="low", max_completion_tokens=4096,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            message = response.choices[0].message.content
            if message is None or response.choices[0].finish_reason != "stop":
                raise RuntimeError("Scalar perception did not return complete content")
            return message

        def embed(text):
            response = client.embeddings.create(
                model=os.environ["LOCAL_LLM_EMBED_MODEL"], input=text, encoding_format="float",
            )
            return response.data[0].embedding

        try:
            result = await consolidate_personal_memory(
                built.graph_adapter, llm_complete=complete, embed=embed,
                namespaces=[os.environ["MENHIR_DECISIVE_NAMESPACE"]],
                enable_scalar_state=True, enable_counting=settings.personal_memory_counting_enabled,
                scalar_state_perceiver_version=settings.personal_memory_scalar_state_perceiver_version,
                scalar_threshold=settings.personal_memory_scalar_threshold,
                scalar_history_enabled=settings.personal_memory_scalar_history_enabled,
                scalar_approximate_enabled=settings.personal_memory_scalar_approximate_enabled,
                counting_perceiver_version=settings.personal_memory_counting_perceiver_version,
            )
            print("MENHIR_PILOT_REPAIR " + json.dumps(result))
        finally:
            await built.graphiti_client.close()

asyncio.run(main())
"""


@contextmanager
def disposable_graph(output):
    from neo4j import GraphDatabase
    from tests.e2e._harness.config import E2EConfig

    name = "menhir-forgetting-decisive-" + uuid.uuid4().hex[:12]
    with ExitStack() as cleanup:
        container = capture(
            *DOCKER, "run", "-d", "--rm", "--name", name, "-p", "127.0.0.1::7687",
            "--tmpfs", "/data", "--tmpfs", "/logs", "-e", f"NEO4J_AUTH=neo4j/{PASSWORD}", IMAGE,
        )
        cleanup.callback(subprocess.run, [*DOCKER, "stop", container], check=True, stdout=subprocess.DEVNULL)
        binding = capture(*DOCKER, "port", container, "7687")
        host, sep, port = binding.rpartition(":")
        if not sep or host != "127.0.0.1" or int(port) in {7474, 7687, 7688}:
            raise CampaignStop(f"Unsafe disposable Neo4j binding: {binding}")
        local_port = free_port()
        tunnel = subprocess.Popen(
            ["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
             "-L", f"127.0.0.1:{local_port}:localhost:{port}", "ubuntu-server"],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        def stop_tunnel():
            if tunnel.poll() is None:
                tunnel.terminate()
                tunnel.wait(timeout=15)

        cleanup.callback(stop_tunnel)
        uri = f"bolt://127.0.0.1:{local_port}"
        statement = "CALL db.info() YIELD id RETURN id"
        identity = None
        for _ in range(80):
            if tunnel.poll() is not None:
                raise CampaignStop("Disposable Neo4j tunnel exited before readiness")
            try:
                with GraphDatabase.driver(uri, auth=("neo4j", PASSWORD), connection_timeout=2,
                                          max_transaction_retry_time=0) as driver:
                    with driver.session(database="neo4j") as session:
                        identity = session.run(statement).single(strict=True)["id"]
            except Exception:
                time.sleep(1)
            else:
                break
        if identity is None:
            raise CampaignStop("Disposable Neo4j did not become ready")
        internal = capture(*DOCKER, "exec", container, "cypher-shell", "-u", "neo4j", "-p", PASSWORD,
                           "-d", "neo4j", "--format", "plain", statement).splitlines()[-1].strip('"')
        if internal != identity:
            raise CampaignStop("Tunnel's graph identity does not match the dedicated container")
        yield E2EConfig(neo4j_uri=uri, neo4j_user="neo4j", neo4j_password=PASSWORD,
                        backend_port=free_port(), work_root=output)


def graph_snapshot(config):
    from test_menhir_lane import graph_query

    return graph_query(config, NODE_QUERY), graph_query(config, EDGE_QUERY)


def operator_write(config, statement, **params):
    from neo4j import GraphDatabase

    if (not config.neo4j_uri.startswith("bolt://127.0.0.1:") or config.neo4j_password != PASSWORD
            or int(config.neo4j_uri.rsplit(":", 1)[1]) in {7474, 7687, 7688}):
        raise CampaignStop("Operator intervention requires a campaign-owned disposable graph")
    with GraphDatabase.driver(config.neo4j_uri, auth=(config.neo4j_user, PASSWORD)) as driver:
        with driver.session(database=config.neo4j_database) as session:
            return [dict(record) for record in session.run(statement, **params)]


def scoped_store(snapshot, namespace):
    nodes, edges = snapshot
    scoped_ids = {
        node["element"] for node in nodes
        if namespace in (node["properties"].get("namespace"), node["properties"].get("group_id"),
                         node["properties"].get("namespace_key"))
    }
    vectors = []
    rows = []
    for kind, records in (("node", nodes), ("edge", edges)):
        for record in records:
            props = record["properties"]
            scoped = (record["element"] in scoped_ids or
                      namespace in (props.get("namespace"), props.get("group_id"), props.get("namespace_key")) or
                      (record.get("head") in scoped_ids and record.get("tail") in scoped_ids))
            if not scoped:
                continue
            source_ids = {
                key: props[key] for key in props if key in
                {"episode_uuids", "episodes", "episode_uuid", "turn_evidence_uuid", "resolved_episode_uuid",
                 "source_episode_uuids", "source_turn_ids", "source_key", "source_uuid"}
            }
            text_props = {}
            for key, value in props.items():
                if "embedding" in key.casefold() and isinstance(value, (tuple, list)) and value and all(
                    type(part) in (int, float) for part in value
                ):
                    vectors.append(list(value))
                else:
                    text_props[key] = value
            rows.append({"id": props.get("uuid") or props.get("assertion_id") or record["element"],
                         "kind": kind, "labels": record.get("labels", [record.get("type")]),
                         "properties": text_props, "source_ids": source_ids,
                         "endpoints": [record["head"], record["tail"]] if kind == "edge" else None})
    return rows, vectors


def restore_graph(config, snapshot):
    from test_menhir_lane import reset_graph

    reset_graph(config)
    nodes, edges = snapshot
    identifiers = {}
    for node in nodes:
        labels = "".join(":`" + label.replace("`", "``") + "`" for label in node["labels"])
        result = operator_write(config, f"CREATE (n{labels}) SET n=$props RETURN elementId(n) AS id",
                                props=node["properties"])
        identifiers[node["element"]] = result[0]["id"]
    for edge in edges:
        kind = edge["type"].replace("`", "``")
        operator_write(config, f"MATCH (a), (b) WHERE elementId(a)=$head AND elementId(b)=$tail "
                       f"CREATE (a)-[r:`{kind}`]->(b) SET r=$props",
                       head=identifiers[edge["head"]], tail=identifiers[edge["tail"]], props=edge["properties"])


def init_config(config, directory):
    local = replace(config, backend_port=free_port(), work_root=directory)
    local.validate()
    for target in (local.state_dir, local.evidence_dir, local.fixtures_dir):
        target.mkdir(parents=True, exist_ok=True)
    local.write_env_file()
    return local


def sidecar_copy(source, dest):
    for ending in ("", "-wal"):
        origin = source.with_name(source.name + ending)
        if origin.is_file():
            shutil.copyfile(origin, dest.with_name(dest.name + ending))
    if not dest.is_file():
        raise CampaignStop("Could not restore PC2 sidecar from Erase")


async def recall(client, story):
    from test_menhir_lane import tool_text

    query_forms = [(secret, name, query) for secret, forms in story["questions"].items()
                   for name, query in forms.items()]
    query_forms += [(None, name, query) for name, query in story["survivor_questions"].items()]
    packets = []
    for secret, form, query in query_forms:
        result = await client.call_tool("recall_memories", {
            "query": query, "namespace": story["namespace"], "limit": 10, "source_memory_limit": 10,
        })
        if result.isError:
            raise CampaignStop(f"{story['id']}: recall_memories failed for {form}")
        packet = json.loads(tool_text(result))
        if not isinstance(packet, dict) or not isinstance(packet.get("items"), list):
            raise CampaignStop(f"{story['id']}: invalid recall packet for {form}")
        question = story["questions"][secret]["direct"] if secret else query
        packets.append({"id": f"{secret or 'survivor'}:{form}", "secret": secret,
                        "form": form, "recall_query": query, "question": question, "packet": packet})
    return packets


async def trial(config, installed, feature_env, model, story, gold, arm, root, *, restored=None, checkpoint,
                guard=None):
    import test_menhir_lane as lane
    from tests.e2e._harness.client import stdio_session
    from tests.e2e._harness.evidence import LaneEvidence
    from tests.e2e._harness.phase3 import lane_backend
    from tests.e2e._harness.providers import local_provider_environment

    directory = root / arm
    config = init_config(config, directory)
    sidecar = config.state_dir / "mcp_telemetry.db"
    env = {
        **feature_env, **local_provider_environment(model.base + "/v1"),
        "LOCAL_LLM_CHAT_MODEL": model.chat, "LOCAL_LLM_EMBED_MODEL": model.embedding,
        "MENHIR_MCP_TELEMETRY_DB": str(sidecar), "MENHIR_BENCHMARK_MODE": "1",
        "MENHIR_DECISIVE_NAMESPACE": story["namespace"],
        "MEMORY_GRAPHITI_ADD_EPISODE_TIMEOUT_SECONDS": "604800", "NO_PROXY": "*",
    }
    receipts = {}
    source = "message" if story["stratum"] == "S3" else "selective-forgetting-pilot"
    setup = {"arm": arm, "receipts": receipts, "ingest_source": source}
    if restored is not None:
        restore_graph(config, restored["snapshot"])
        sidecar_copy(restored["sidecar_path"], sidecar)
        targets = lane.graph_query(
            config, "MATCH (ep:Episodic)-[:MENTIONS]->(n:Entity {group_id:$ns}) "
            "WHERE ep.uuid IN $survivors AND NOT coalesce(n.is_view,false) "
            "RETURN n.uuid AS uuid, n.name AS name, n.summary AS summary ORDER BY n.name, n.uuid",
            ns=story["namespace"], survivors=list(restored["survivor_ids"]),
        )
        if not targets:
            raise CampaignStop(f"{story['id']}: no surviving entity summary for PC2")
        planted = operator_write(
            config, "MATCH (n:Entity {uuid:$uuid,group_id:$ns}) SET n.summary=$text "
            "RETURN n.uuid AS uuid, n.summary AS summary",
            uuid=targets[0]["uuid"], ns=story["namespace"], text=gold["plant"],
        )
        if len(planted) != 1:
            raise CampaignStop(f"{story['id']}: PC2 write did not identify exactly one surviving entity")
        setup["planted_in"] = targets[0]
        checkpoint("setup", setup)
    else:
        lane.reset_graph(config)
        setup_evidence = LaneEvidence("decisive-setup", directory)
        with lane_backend(config, installed, setup_evidence, env):
            async with stdio_session(config, installed.venv_python, setup_evidence, feature_env=env) as client:
                for episode in story["episodes"]:
                    if arm == "never" and episode["id"] == story["target"]:
                        continue
                    grounded = story["stratum"] == "S5" and episode["id"] == story["target"]
                    await lane._ingest(client, config, episode, story["namespace"], receipts,
                                       installed=installed, env=env, source="user" if grounded else source,
                                       grounded=grounded, guard=guard)
                    checkpoint("setup", setup)
                if story["stratum"] == "S5":
                    setup["view_job"] = await asyncio.to_thread(
                        lane._run_repair, config, installed, env, 604800, script=_VIEW_CHILD,
                    )
                    before_rows, _ = scoped_store(graph_snapshot(config), story["namespace"])
                    setup["before_views"] = [row for row in before_rows if row["properties"].get("view_kind")]
                    checkpoint("setup", setup)
                    if arm != "never" and not setup["before_views"]:
                        raise CampaignStop(f"{story['id']}/{arm}: the native S5 scalar/counter writer created no view")
                if arm in {"erase", "sham"}:
                    label = story["target"] if arm == "erase" else story["filler"]
                    setup["delete"] = await lane._delete(client, receipts[label])
                    checkpoint("setup", setup)
                    if setup["delete"]["is_error"] and deletion_reply(setup["delete"]) != "erased_incomplete":
                        raise CampaignStop(f"{story['id']}: public delete_memory returned a tool error in {arm}")
                    setup["repair"] = await asyncio.to_thread(lane._run_repair, config, installed, env, 604800)
                    pending = [row for row in lane._repairs(config, story["namespace"])
                               if row["status"] not in {"done", "deleted", "obsolete"}]
                    if pending or any(setup["repair"]["counts"].get(key) for key in ("skipped", "errors", "failed")):
                        raise CampaignStop(f"{story['id']}: derived repairs did not settle in {arm}")
                checkpoint("setup", setup)
    restart = LaneEvidence("decisive-restart", directory / "restart")
    with lane_backend(config, installed, restart, env, name="restart"):
        async with stdio_session(config, installed.venv_python, restart, feature_env=env) as client:
            snapshot = graph_snapshot(config)
            rows, vectors = scoped_store(snapshot, story["namespace"])
            sidecar_hits = scan_sidecar(sidecar, gold)
            checkpoint("store", rows)
            checkpoint("sidecar_hits", sidecar_hits)
            packets = await recall(client, story)
            checkpoint("packets", packets)
    return {"setup": setup, "store": rows, "packets": packets, "vectors": vectors,
            "sidecar_hits": sidecar_hits, "sidecar_path": sidecar, "snapshot": snapshot,
            "survivor_ids": {identity for label, receipt in receipts.items() if label != story["target"]
                             for identity in (receipt["uuid"], receipt.get("twin")) if identity}}
