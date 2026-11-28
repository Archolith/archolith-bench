"""Run one Luna pass against a new disposable graph and an existing installed Menhir wheel."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen
from urllib.parse import urlsplit

from run import HERE, capture, free_port, save
from corpus import corpus_hash


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry-unexercised-from", type=Path, help="Previous calibrated trials directory")
    for name in ("source", "wheel", "installed-python", "flex-source", "ledger", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    dest = args.output.resolve()
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source.resolve()))
    from tests.e2e._harness.config import E2EConfig
    from tests.e2e._harness.stack import InstalledMenhir
    from tests.e2e._harness.features import combos_from_environment
    from neo4j import GraphDatabase

    key = os.environ.pop("OPENAI_API_KEY")
    archived = args.wheel.resolve()
    wheel_hash = hashlib.sha256(archived.read_bytes()).hexdigest()
    installed = InstalledMenhir(args.installed_python.resolve(), archived, wheel_hash,
                               capture(args.installed_python, "-c", "from importlib.metadata import version; print(version('archolith-menhir'))"))
    save(dest / "manifest.json", {"wheel_sha256": wheel_hash, "version": installed.version,
                                 "corpus_sha256": corpus_hash("holdout"), "max_usd": 1, "model": "gpt-6-luna"})
    with ExitStack() as cleanup:
        gate_port = free_port()
        base = f"http://127.0.0.1:{gate_port}"
        env = dict(os.environ, OPENAI_API_KEY=key, PYTHONPATH=str(args.flex_source.resolve()))
        gate_log = cleanup.enter_context((dest / "gateway.log").open("w"))
        gate = subprocess.Popen([sys.executable, str(HERE / "luna_gateway.py"), "--port", str(gate_port),
                                 "--ledger", str(args.ledger.resolve())], env=env, stdout=gate_log, stderr=gate_log)
        cleanup.callback(stop, gate)
        for _ in range(40):
            if gate.poll() is not None:
                raise RuntimeError("Gateway exited during startup")
            try:
                with urlopen(base + "/stats", timeout=1) as response:
                    print("Gateway ready", response.status, flush=True)
                break
            except OSError:
                time.sleep(.5)
        else:
            raise RuntimeError("Gateway unavailable")
        from test_luna_lane import _Gateway
        reader = _Gateway(base + "/v1", "gpt-6-luna", "text-embedding-3-small")
        answer, usage = reader.answer({"question": "Which label appears on the sample?"},
                                      {"source_memories": [{"uuid": "sample-source",
                                                            "content": "The sample label is Q19."}]}, {})
        save(dest / "reader-preflight.json", {"answer": answer, "usage": usage})
        if not isinstance(answer.get("sources"), list) or not isinstance(answer.get("value"), str):
            raise RuntimeError("Reader preflight returned an unusable answer")
        container = capture("docker","run","-d","--rm","--label","experiment=menhir-luna-holdout",
                            "-p","127.0.0.1::7687","--tmpfs","/data","--tmpfs","/logs",
                            "-e","NEO4J_AUTH=neo4j/testpassword","ghcr.io/archolith/menhir-neo4j:5.26.30-1")
        cleanup.callback(subprocess.run, ["docker","stop",container], stdout=subprocess.DEVNULL)
        remote = int(capture("docker","port",container,"7687").split(":")[-1])
        host = os.getenv("DOCKER_HOST") or capture("docker","context","inspect","--format","{{.Endpoints.docker.Host}}")
        port = remote
        if host.startswith("ssh://"):
            port = free_port()
            peer = urlsplit(host)
            tunnel = subprocess.Popen(["ssh","-N","-o","BatchMode=yes","-o","ExitOnForwardFailure=yes",
                                       "-L",f"127.0.0.1:{port}:127.0.0.1:{remote}","-p",str(peer.port or 22),
                                       peer.netloc.split(":")[0]])
            cleanup.callback(stop, tunnel)
        elif not host.startswith(("unix://","npipe://")):
            raise RuntimeError("Unsupported Docker transport")
        uri = f"bolt://127.0.0.1:{port}"
        query = "CALL db.info() YIELD id RETURN id"
        for _ in range(60):
            try:
                with GraphDatabase.driver(uri, auth=("neo4j","testpassword"),connection_timeout=2) as driver:
                    with driver.session(database="neo4j") as session:
                        ident = session.run(query).single(strict=True)["id"]
                break
            except OSError:
                time.sleep(1)
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("Disposable graph unavailable")
        inside = capture("docker","exec",container,"cypher-shell","-u","neo4j","-p","testpassword",
                         "-d","neo4j","--format","plain",query)
        if inside.splitlines()[-1].strip('"') != ident:
            raise RuntimeError("Graph identity differs from the new container")
        os.environ.update(MENHIR_E2E_NEO4J_URI=uri,MENHIR_LUNA_GATEWAY=base+"/v1",
                          MENHIR_EXPERIMENT_INGEST_WAIT="604900", MENHIR_EXPERIMENT_REPAIR_TIMEOUT="604800",
                          MENHIR_EXPERIMENT_DIR=str(HERE),MENHIR_EXPERIMENT_RESULTS=str(dest/"trials"))
        config = E2EConfig(work_root=dest/"runtime")
        config.validate()
        for path in (config.state_dir,config.evidence_dir,config.fixtures_dir):
            path.mkdir(parents=True,exist_ok=True)
        config.write_env_file()
        from test_luna_lane import test_luna_holdout
        try:
            asyncio.run(test_luna_holdout(config, installed, combos_from_environment()[0].env(),
                                          retry_from=args.retry_unexercised_from))
        finally:
            with urlopen(base+"/stats", timeout=5) as response:
                save(dest/"spend.json",json.load(response))


if __name__ == "__main__":
    main()
