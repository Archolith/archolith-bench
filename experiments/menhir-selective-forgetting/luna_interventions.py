"""Targeted schedule interventions for disposable installed-stack holdout trials."""

from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class _ExtractionGate:
    def __init__(self, marker):
        self.marker = marker.casefold()
        self.env = {}
        self.evidence = {}
        self.finished = threading.Event()
        self._held = threading.Event()
        self._release = threading.Event()
        self._lock = threading.Lock()

    def _hold(self):
        with self._lock:
            if self._held.is_set() or self._release.is_set():
                return False
            self.evidence["response_held_at"] = time.monotonic()
            self._held.set()
        self.evidence["released_by_runner"] = self._release.wait(75)
        return True

    def wait(self, timeout):
        return self._held.wait(timeout)

    def release(self):
        self._release.set()


@contextmanager
def pausable_gateway(env, marker):
    """Withhold one successful target-extraction response from an existing budget gateway."""
    upstream = urlsplit(env["LOCAL_LLM_BASE_URL"])
    if (
        upstream.scheme != "http"
        or not upstream.hostname
        or not ipaddress.ip_address(upstream.hostname).is_loopback
        or upstream.username
        or upstream.password
        or upstream.path.rstrip("/") != "/v1"
        or upstream.query
        or upstream.fragment
    ):
        raise ValueError("Pausable gateway requires a numeric loopback HTTP /v1 endpoint")
    origin = f"{upstream.scheme}://{upstream.netloc}"
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    gate = _ExtractionGate(marker)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _forward(self):
            path = urlsplit(self.path)
            if path.scheme or path.netloc or path.path not in {
                "/v1/models", "/v1/chat/completions", "/v1/embeddings",
            }:
                self.send_error(404)
                return
            body = None
            is_target = False
            if self.command == "POST":
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8 * 1024 * 1024:
                    self.send_error(413)
                    return
                body = self.rfile.read(length)
                if path.path == "/v1/chat/completions":
                    prompt = body.decode("utf-8").casefold()
                    is_target = "<current messages>" in prompt and gate.marker in prompt
            request = Request(
                origin + self.path,
                data=body,
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer test-only"},
                method=self.command,
            )
            try:
                try:
                    response = opener.open(request, timeout=90)
                except HTTPError as exc:
                    response = exc
                with response:
                    data = response.read()
                    status = response.status
                    content_type = response.headers.get("Content-Type", "application/json")
            except (URLError, TimeoutError):
                self.send_error(502)
                return
            held = is_target and status == 200 and gate._hold()
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                if held:
                    gate.evidence["response_delivered"] = False
            else:
                if held:
                    gate.evidence["response_delivered"] = True
            finally:
                if held:
                    gate.evidence["response_finished_at"] = time.monotonic()
                    gate.finished.set()

        do_GET = _forward
        do_POST = _forward

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        gate.env = {"LOCAL_LLM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1"}
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield gate
        finally:
            gate.release()
            server.shutdown()
            thread.join()


def interrupt_and_recover(config, installed, env, entry, directory, timeout=45):
    """Crash an installed coordinator after durable prepare, then replay in a fresh process."""
    from tests.e2e._harness.config import child_environment

    work = Path(directory) / "crash"
    work.mkdir(exist_ok=False)
    signal = work / "boundary.json"
    db = Path(env["MENHIR_MCP_TELEMETRY_DB"]).resolve()
    target = entry["uuid"]
    namespace = entry["namespace"]
    command = [str(installed.venv_python), str(Path(__file__).resolve())]
    child = {
        "cwd": config.state_dir,
        "env": child_environment(config, **env),
        "encoding": "utf-8",
    }
    evidence = {"exercised": False, "boundary": "after_prepare",
                "writer": "installed erasure coordinator subprocess"}
    with (work / "writer.log").open("w", encoding="utf-8") as log:
        writer = subprocess.Popen(
            [*command, "writer", target, namespace, str(signal.resolve())],
            stdout=log, stderr=subprocess.STDOUT, **child,
        )
        try:
            deadline = time.monotonic() + timeout
            while not signal.is_file() and writer.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
            if not signal.is_file() or writer.poll() is not None:
                evidence["reason"] = "Writer did not reach the requested interruption boundary"
                return evidence
            boundary = json.loads(signal.read_text(encoding="utf-8"))
            with closing(sqlite3.connect(db)) as conn:
                row = conn.execute(
                    "SELECT state, owner_token, request_json FROM graph_operations "
                    "WHERE op_id = ? AND operation_kind = 'EXPLICIT_ERASURE' AND target_uuid = ?",
                    (boundary["op_id"], target),
                ).fetchone()
                subjects = conn.execute(
                    "SELECT count(*) FROM erasure_subjects WHERE op_id = ? "
                    "AND subject_type = 'NODE_UUID' AND subject_value = ? AND purged_at IS NULL",
                    (boundary["op_id"], target),
                ).fetchone()[0]
            request = json.loads(row[2]) if row else {}
            if (
                not (boundary["pid"] == writer.pid or
                     (os.name == "nt" and boundary.get("parent_pid") == writer.pid))
                or not row
                or row[:2] != ("PREPARED", boundary["owner_token"])
                or target not in request.get("targets", [])
                or request.get("caller_namespace") != namespace
                or subjects != 1
            ):
                evidence["reason"] = "Durable prepared operation did not match the writer and target"
                return evidence
            evidence.update(op_id=boundary["op_id"], state_at_kill=row[0])
            signal.with_suffix(".crash").touch()
            writer.wait(timeout=timeout)
        finally:
            if writer.poll() is None:
                writer.kill()
            writer.wait(timeout=timeout)
    evidence["killed_exitcode"] = writer.returncode
    if writer.returncode == 0:
        evidence["reason"] = "Writer was not observed to terminate abnormally"
        return evidence

    try:
        replay = subprocess.run(
            [*command, "replay", target, namespace, str(signal.resolve())],
            capture_output=True, timeout=timeout, check=False, **child,
        )
    except subprocess.TimeoutExpired:
        evidence["reason"] = "Fresh guarded replay timed out"
        return evidence
    finally:
        signal.unlink(missing_ok=True)
    (work / "replay.log").write_text(replay.stdout + replay.stderr, encoding="utf-8")
    lines = [line for line in replay.stdout.splitlines() if line.startswith("LUNA_REPLAY ")]
    if replay.returncode or len(lines) != 1:
        evidence["reason"] = f"Fresh guarded replay did not complete (exit {replay.returncode})"
        return evidence
    evidence["replay"] = json.loads(lines[0].split(" ", 1)[1])
    evidence["exercised"] = evidence["replay"] == {"outcome": "REPLAYED", "state": "COMMITTED"}
    if not evidence["exercised"]:
        evidence["reason"] = "Fresh replay did not commit the prepared erasure"
    return evidence


def _crash_worker(action, target, namespace, signal_path):
    from menhir.infrastructure import operation_owner
    from menhir.infrastructure.erasure_subjects import ErasureSubjectStore
    from menhir.infrastructure.graph_operations import GraphOperationsJournal
    from menhir.infrastructure.memory_graph_adapter import MemoryGraphAdapter
    from menhir.infrastructure.neo4j import Neo4jRepository
    from menhir.services.erasure_coordinator import ErasureCoordinator

    signal = Path(signal_path)
    db = Path(os.environ["MENHIR_MCP_TELEMETRY_DB"])
    with Neo4jRepository(
        uri=os.environ["NEO4J_URI"], database=os.environ["NEO4J_DATABASE"],
        user=os.environ["NEO4J_USER"], password=os.environ["NEO4J_PASSWORD"],
    ) as graph:
        coordinator = ErasureCoordinator(
            graph_adapter=MemoryGraphAdapter(neo4j=graph),
            journal=GraphOperationsJournal(db_path=db),
            subjects=ErasureSubjectStore(db_path=db),
        )
        if action == "writer":
            def stop_at_prepare(*, op_id, owner_token, **_kwargs):
                pending = signal.with_suffix(".tmp")
                pending.write_text(
                    json.dumps({"op_id": op_id, "owner_token": owner_token, "pid": os.getpid(),
                                "parent_pid": os.getppid()}),
                    encoding="utf-8",
                )
                pending.replace(signal)
                while not signal.with_suffix(".crash").is_file():
                    time.sleep(.05)
                os._exit(71)

            coordinator._erase_and_verify = stop_at_prepare
            coordinator.erase_memory(target, caller_namespace=namespace)
            raise RuntimeError("Installed erasure returned without reaching durable prepare")

        boundary = json.loads(signal.read_text(encoding="utf-8"))
        op_id = boundary["op_id"]
        writer_token = boundary["owner_token"]
        journal = coordinator.journal
        # Accelerate the otherwise elapsed lease on this one dead owner. The product's
        # claim and replay guards still decide whether to recover the operation.
        with closing(sqlite3.connect(db)) as conn, conn:
            expired = conn.execute(
                "UPDATE graph_operations SET owner_lease_expires_at = '2000-01-01T00:00:00+00:00' "
                "WHERE op_id = ? AND state = 'PREPARED' AND owner_token = ?",
                (op_id, writer_token),
            )
            if expired.rowcount != 1:
                raise RuntimeError("Dead owner's prepared lease no longer matches")
        if not journal.attest_owner_death(
            op_id, attested_by="holdout harness observed the writer exit at the prepare boundary",
            expected_owner_token=writer_token,
        ):
            raise RuntimeError("Writer death could not be attested")
        token = operation_owner.new_claim_token()
        if not journal.claim_abandoned_operation(op_id, owner_token=token):
            raise RuntimeError("Prepared operation could not be claimed")
        outcome, _diagnostics = coordinator.replay_prepared_row(journal.get(op_id), owner_token=token)
        print("LUNA_REPLAY " + json.dumps({"outcome": outcome, "state": journal.get(op_id)["state"]}))


if __name__ == "__main__":
    _crash_worker(*sys.argv[1:])
