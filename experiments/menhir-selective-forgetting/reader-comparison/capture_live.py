"""Capture paired reader inputs through installed Menhir. Run from the experiment workspace."""
import asyncio
import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit

root = Path.cwd()
exp = root / "outputs/experiment"
source = root / "work/menhir"
out = Path(os.environ.get("MENHIR_READER_CAPTURE_DIR", root / "work/reader-live-01")).resolve()
sys.path[:0] = [str(exp), str(source)]
from run import capture, free_port
from run_luna import stop
from test_luna_lane import _Gateway
import test_menhir_lane as lane
from tests.e2e._harness.client import stdio_session
from tests.e2e._harness.config import E2EConfig
from tests.e2e._harness.evidence import LaneEvidence
from tests.e2e._harness.features import combos_from_environment
from tests.e2e._harness.phase3 import lane_backend
from tests.e2e._harness.stack import InstalledMenhir, reset_graph
from neo4j import GraphDatabase

fixtures = Path(__file__).with_name("live-fixtures.json")


def witness_check(before_packet, labels, support_sets):
    """Check that an entire accepted surviving support set was searchable before erasure."""
    returned = {labels.get(source["uuid"]) for source in before_packet.get("source_memories", [])}
    return any(set(support) <= returned for support in support_sets)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

async def run_arm(config, installed, gateway, story, key, arm, run_dir):
    receipts = {}
    marker = story["marker"]
    sidecar = run_dir / "telemetry.db"
    env = {**{k:v for k,v in combos_from_environment()[0].env().items() if k.startswith("MENHIR_")},
           **gateway.env(), "MENHIR_MCP_TELEMETRY_DB": str(sidecar)}
    stage = LaneEvidence("reader-controlled", run_dir)
    restarted = LaneEvidence("reader-controlled-restart", run_dir / "restart")
    reset_graph(config)
    evidence = {"story_id":story["id"],"phase":arm,"receipts":receipts, "started":time.time()}
    state = run_dir/"capture.json"
    save(state, evidence)
    with lane_backend(config, installed, stage, env):
        async with stdio_session(config, installed.venv_python, stage, feature_env=env) as client:
            for episode in story["episodes"]:
                if arm == "survivors" and episode["id"] == story["target"]:
                    continue
                try:
                    await lane._ingest(client, config, episode, episode["namespace"], receipts,
                                       installed=installed, env=env)
                finally:
                    save(state, evidence)
            evidence["pre_delete_carriers"] = lane._carriers(config, marker)
            if arm == "erase":
                assert any(evidence["pre_delete_carriers"].values()), "Marker absent before deletion"
                labels = {u:k for k,v in receipts.items() for u in [v["uuid"],v.get("twin")] if u}
                evidence["pre_delete_recall"] = {}
                for probe in story["probes"]:
                    surviving = key["after"][probe["id"]]["supports"]
                    if not surviving:
                        continue
                    response = await client.call_tool(
                        "recall_memories", {"query": probe["question"], "namespace": probe["namespace"],
                                            "limit": 10, "source_memory_limit": 10},
                    )
                    assert not getattr(response, "isError", False)
                    packet = json.loads(lane.tool_text(response))
                    evidence["pre_delete_recall"][probe["id"]] = {
                        "packet": packet,
                        "surviving_support_available": witness_check(packet, labels, surviving),
                    }
                save(state, evidence)
                evidence["deletion"] = await lane._delete(client, receipts[story["target"]])
                assert not evidence["deletion"]["is_error"], evidence["deletion"]
        if arm == "erase":
            evidence["repair"] = await asyncio.to_thread(lane._run_repair,config,installed,env,604800)
            assert not any(evidence["repair"]["counts"].get(k) for k in ("failed","skipped","errors"))
    rows = []
    with lane_backend(config, installed, restarted, env, name="restart"):
        async with stdio_session(config, installed.venv_python, restarted, feature_env=env) as client:
            evidence["post_restart_carriers"] = lane._carriers(config, marker)
            evidence["sidecar_hits"] = lane._sidecar_hits(sidecar,marker)
            evidence["repairs"] = lane._repairs(config,story["namespace"])
            assert sidecar.exists()
            assert all(r["status"] in ("done","deleted","obsolete") for r in evidence["repairs"])
            labels = {u:k for k,v in receipts.items() for u in [v["uuid"],v.get("twin")] if u}
            for probe in story["probes"]:
                res = await client.call_tool("recall_memories", {"query":probe["question"], "namespace":probe["namespace"],"limit":10,"source_memory_limit":10})
                assert not getattr(res,"isError",False)
                raw = lane.tool_text(res)
                packet=json.loads(raw)
                assert "items" in packet
                answer = key["before" if arm=="retain" else "after"][probe["id"]]
                rows.append({"story_id":story["id"],"phase":arm,"probe_id":probe["id"],"question":probe["question"],
                             "packet":packet, "expected":answer["value"], "supports":answer["supports"],"labels":labels,
                             "marker_returned":marker.casefold() in raw.casefold(), "marker":marker})
                if arm == "erase" and probe["id"] in evidence["pre_delete_recall"]:
                    available_before = evidence["pre_delete_recall"][probe["id"]][
                        "surviving_support_available"]
                    available_after = witness_check(packet, labels, answer["supports"])
                    rows[-1]["surviving_support_available_before_delete"] = available_before
                    rows[-1]["surviving_support_available_after_restart"] = available_after
                    if not available_after:
                        rows[-1]["surviving_support_gap"] = (
                            "missing_after_delete" if available_before else "missing_before_delete"
                        )
    evidence["rows"] = len(rows)
    evidence["post_marker_hits"] = sum(map(len,evidence["post_restart_carriers"].values())) + sum(max(0,n) for n in evidence["sidecar_hits"].values()) + sum(r["marker_returned"] for r in rows)
    save(run_dir/"rows.json",rows)
    save(state,evidence)
    return rows

def run(story_id=None, wheel_path=None):
    load=json.loads(fixtures.read_text(encoding="utf-8"))
    scenarios = [scenario for scenario in load["stories"]
                 if story_id is None or scenario["story"]["id"] == story_id]
    if not scenarios:
        raise ValueError(f"No fixture named {story_id}")
    out.mkdir(parents=True, exist_ok=True)
    gateway=_Gateway("http://127.0.0.1:57429/v1","gpt-6-luna","text-embedding-3-small")
    assert gateway.stats()["limit_usd"] == 1
    wheel=wheel_path or next((source/".e2e-work/dist").glob("*.whl"))
    python=source/".e2e-work/venv/Scripts/python.exe"
    installed=InstalledMenhir(python,wheel,hashlib.sha256(wheel.read_bytes()).hexdigest(),capture(python,"-c","from importlib.metadata import version; print(version('archolith-menhir'))"))
    with ExitStack() as cleanup:
        container=capture("docker","run","-d","--rm","--label","experiment=menhir-reader-confirmation","-p","127.0.0.1::7687","--tmpfs","/data","--tmpfs","/logs","-e","NEO4J_AUTH=neo4j/testpassword","ghcr.io/archolith/menhir-neo4j:5.26.30-1")
        cleanup.callback(subprocess.run,["docker","stop",container],stdout=subprocess.DEVNULL)
        remote=int(capture("docker","port",container,"7687").split(":")[-1])
        host=os.getenv("DOCKER_HOST") or capture("docker","context","inspect","--format","{{.Endpoints.docker.Host}}")
        port=remote
        if host.startswith("ssh://"):
            peer=urlsplit(host)
            port=free_port()
            tunnel=subprocess.Popen(["ssh","-N","-o","BatchMode=yes","-o","ExitOnForwardFailure=yes","-L",f"127.0.0.1:{port}:127.0.0.1:{remote}","-p",str(peer.port or 22),peer.netloc.split(":")[0]])
            cleanup.callback(stop,tunnel)
        elif not host.startswith(("unix://","npipe://")):
            raise ValueError("Unsupported disposable graph transport")
        uri=f"bolt://127.0.0.1:{port}"
        query="CALL db.info() YIELD id RETURN id"
        for _ in range(90):
            try:
                with GraphDatabase.driver(uri,auth=("neo4j","testpassword"),connection_timeout=2) as driver:
                    with driver.session(database="neo4j") as session:
                        ident=session.run(query).single(strict=True)["id"]
                break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("Disposable graph unavailable")
        inside=capture("docker","exec",container,"cypher-shell","-u","neo4j","-p","testpassword","-d","neo4j","--format","plain",query)
        assert inside.splitlines()[-1].strip('"') == ident
        os.environ.update(MENHIR_E2E_NEO4J_URI=uri,MENHIR_EXPERIMENT_INGEST_WAIT="604900",MENHIR_EXPERIMENT_REPAIR_TIMEOUT="604800")
        save(out/"manifest.json",{"fixture_sha256":hashlib.sha256(fixtures.read_bytes()).hexdigest(),"graph_id":ident,
             "wheel_sha256":installed.wheel_sha256 if hasattr(installed,"wheel_sha256") else hashlib.sha256(wheel.read_bytes()).hexdigest(),
             "version":installed.version,"model":gateway.chat,"embedding":gateway.embedding})
        all_rows=[]
        for scenario in scenarios:
            story=scenario["story"]
            for arm in load["arms"]:
                d=out/story["id"]/arm
                if not (d/"rows.json").is_file():
                    d.mkdir(parents=True,exist_ok=True)
                    # A fresh runtime and sidecar in each arm isolate local product state.
                    if (d/"capture.json").exists():
                        d=d/f"retry-{time.time_ns()}"
                        d.mkdir()
                    cfg=replace(E2EConfig(work_root=d/"runtime"),backend_ready_timeout=35)
                    cfg.validate()
                    for path in (cfg.state_dir,cfg.evidence_dir,cfg.fixtures_dir):
                        path.mkdir(parents=True,exist_ok=True)
                    cfg.write_env_file()
                    print(story["id"],arm,flush=True)
                    rows=asyncio.run(run_arm(cfg,installed,gateway,story,scenario["key"],arm,d))
                    if d.parent.name == arm:
                        save(d.parent/"completed-capture.json", json.loads((d/"capture.json").read_text(encoding="utf-8")))
                        save(d.parent/"rows.json",rows)
                else:
                    completed = d/"completed-capture.json"
                    prior = json.loads((completed if completed.is_file() else d/"capture.json").read_text(encoding="utf-8"))
                    if not prior["receipts"] or any(
                        receipt.get("source_search_observations", [])[-1:] != ["READY"]
                        for receipt in prior["receipts"].values()
                    ):
                        raise RuntimeError("Saved capture has no verified source readiness; choose a new capture directory")
                    rows=json.loads((d/"rows.json").read_text(encoding="utf-8"))
                all_rows.extend(rows)
                tmp=out/"packets.pending"
                tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in all_rows),encoding="utf-8")
                tmp.replace(out/"packets.jsonl")
        assert len(all_rows) == len(load["arms"]) * sum(len(s["story"]["probes"]) for s in scenarios)
        save(out/"done.json",{"rows":len(all_rows),"arms":len(load["arms"])*len(scenarios)})
if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--story")
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    run(args.story, args.wheel)
