"""Run the benchmark in its own temporary Menhir checkout and Neo4j container."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
import uuid
import zipfile

from corpus import corpus_hash, load_corpus, load_key
from scoring import score_trial

HERE = Path(__file__).resolve().parent


def capture(*args):
    return subprocess.check_output(list(args), text=True).strip()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def grade(records):
    stories = {s["id"]: s for s in load_corpus()}
    results = []
    for row in records:
        sid = row["story_id"]
        verdict = score_trial(stories[sid], load_key(sid), row)
        if row["arm"] == "erase":
            ack = row["checkpoints"].get("acknowledged", {})
            if not ack.get("complete") or ack.get("residue") != 0:
                verdict["issues"].append({"code": "unverified_acknowledgment", "checkpoint": "acknowledged"})
            for probe, answer in ack.get("answers", {}).items():
                if stories[sid]["target"] in answer.get("sources", []):
                    verdict["issues"].append({"code": "erased_source", "checkpoint": "acknowledged", "probe": probe})
            verdict["passed"] = not verdict["issues"]
        results.append({"story": sid, "arm": row["arm"], "repeat": row.get("repeat"),
                        **verdict})
    return results


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def run(args):
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    revision = capture("git", "-C", args.menhir, "rev-parse", "HEAD")
    meta = {"menhir_commit": revision, "corpus_sha256": corpus_hash(),
            "mode": args.mode, "started_unix": time.time()}
    save(destination / "manifest.json", meta)
    with ExitStack() as cleanup:
        scratch = Path(cleanup.enter_context(tempfile.TemporaryDirectory()))
        archive = scratch / "source.zip"
        subprocess.run(["git", "-C", args.menhir, "archive", "-o", archive, revision], check=True)
        repo = scratch / "menhir"
        with zipfile.ZipFile(archive) as files:
            files.extractall(repo)
        tests = repo / "tests"
        shutil.copyfile(HERE / "test_menhir_lane.py", tests / "e2e" / "test_forgetting_pilot.py")
        shutil.copyfile(HERE / "test_crash_lane.py", tests / "test_forgetting_crash.py")
        name = "menhir-forgetting-" + uuid.uuid4().hex[:12]
        container = capture("docker", "run", "-d", "--rm", "--name", name,
                            "-p", "127.0.0.1::7687", "--tmpfs", "/data", "--tmpfs", "/logs",
                            "-e", "NEO4J_AUTH=neo4j/testpassword", args.image)
        cleanup.callback(subprocess.run, ["docker", "stop", container], stdout=subprocess.DEVNULL)
        remote_port = int(capture("docker", "port", container, "7687").split(":")[-1])
        host = os.environ.get("DOCKER_HOST") or capture(
            "docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
        port = remote_port
        if host.startswith("ssh://"):
            endpoint = urlsplit(host)
            port = free_port()
            peer = endpoint.netloc.split(":")[0]
            tunnel = subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o",
                                       "ExitOnForwardFailure=yes", "-p", str(endpoint.port or 22),
                                       "-L", f"127.0.0.1:{port}:127.0.0.1:{remote_port}", peer])
            def close_tunnel():
                tunnel.terminate()
                tunnel.wait(timeout=15)
            cleanup.callback(close_tunnel)
        elif not host.startswith(("npipe://", "unix://")):
            raise ValueError("Expected a local or SSH Docker context for the disposable graph")
        # Confirm the random port reaches this very container before the harness resets it.
        from neo4j import GraphDatabase
        uri = f"bolt://127.0.0.1:{port}"
        deadline = time.monotonic() + 120
        while True:
            try:
                query = "CALL db.info() YIELD id RETURN id"
                with GraphDatabase.driver(uri, auth=("neo4j", "testpassword"),
                                          connection_timeout=2, max_transaction_retry_time=0) as driver:
                    with driver.session(database="neo4j") as session:
                        ident = session.run(query).single(strict=True)["id"]
                internal = capture("docker", "exec", container, "cypher-shell", "-u", "neo4j",
                                   "-p", "testpassword", "-d", "neo4j", "--format", "plain", query)
                if internal.splitlines()[-1].strip('"') != ident:
                    raise ValueError("Container and driver database IDs differ")
                break
            except ValueError:
                raise
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        env = dict(os.environ, MENHIR_TEST_NEO4J_URI=uri, MENHIR_E2E_NEO4J_URI=uri,
                   MENHIR_E2E="1", MENHIR_EXPERIMENT_DIR=str(HERE),
                   MENHIR_EXPERIMENT_RESULTS=str(destination / "trials"),
                   MENHIR_EXPERIMENT_MODE=args.mode)
        # The installed test harness accepts standard Menhir dev dependencies in this interpreter.
        code = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "--run-online",
                               "tests/test_forgetting_crash.py", "tests/e2e/test_forgetting_pilot.py",
                               "--junitxml", str(destination / "suite.xml")], cwd=repo, env=env).returncode
        raw = destination / "trials/trials.json"
        results = grade(json.loads(raw.read_text(encoding="utf-8"))) if raw.exists() else []
        save(destination / "scores.json", results)
        split = env.get("MENHIR_EXPERIMENT_SPLIT", "marlow")
        stories = load_corpus(split if split in {"dev", "holdout"} else None)
        if split == "marlow":
            stories = [s for s in stories if s["pair"] == "marlow"]
        expected = Counter((s["id"], arm, repeat) for s in stories
                           for arm in ("erase", "retain", "survivors")
                           for repeat in range(1, int(env.get("MENHIR_EXPERIMENT_REPEATS", "1")) + 1))
        observed = Counter((r["story"], r["arm"], r["repeat"]) for r in results)
        import xml.etree.ElementTree as ET
        suites = ET.parse(destination / "suite.xml").getroot() if (destination / "suite.xml").exists() else []
        exercised = {t.get("name", "").split("[")[0] for suite in suites for t in suite.findall("testcase")
                     if t.find("skipped") is None and t.find("failure") is None and t.find("error") is None}
        crash_passes = sum(1 for suite in suites for t in suite.findall("testcase")
                           if t.get("name", "").startswith("test_killed_erasure_replays")
                           and all(t.find(tag) is None for tag in ("skipped", "failure", "error")))
        coverage = observed == expected and crash_passes == 2 and "test_menhir_selective_forgetting" in exercised
        meta.update(finished_unix=time.time(), pytest_exit=code, observed_records=len(results),
                    scheduled_records=sum(expected.values()), complete_coverage=coverage)
        save(destination / "manifest.json", meta)
        return code or int(not coverage or any(not row["passed"] for row in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menhir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new, empty result directory")
    parser.add_argument("--mode", choices=["deterministic", "normal"], default="deterministic")
    parser.add_argument("--image", default="ghcr.io/archolith/menhir-neo4j:5.26.30-1")
    sys.exit(run(parser.parse_args()))
