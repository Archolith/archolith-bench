"""Crash/retry controls for the real erasure coordinator on disposable test stores."""

from contextlib import closing
import json
import multiprocessing
import sqlite3
from uuid import uuid4

import pytest

from menhir.infrastructure import operation_owner
from menhir.infrastructure.erasure_subjects import ErasureSubjectStore
from menhir.infrastructure.graph_operations import GraphOperationsJournal
from menhir.infrastructure.memory_graph_adapter import MemoryGraphAdapter
from menhir.infrastructure.neo4j import Neo4jRepository
from menhir.services import erasure_coordinator
from menhir.services.erasure_coordinator import (
    ERASED,
    GRAPH_ALREADY_ABSENT,
    NOTHING_TO_ERASE,
    ErasureCoordinator,
)

pytestmark = [pytest.mark.online, pytest.mark.timeout(150)]
_TIMEOUT = 45


def _open_coordinator(graph, db):
    return ErasureCoordinator(
        graph_adapter=MemoryGraphAdapter(neo4j=graph),
        journal=GraphOperationsJournal(db_path=db),
        subjects=ErasureSubjectStore(db_path=db),
    )


def _erase_until_boundary(config, db, target, namespace, checkpoint, signal):
    def reached_boundary(*args, **kwargs):
        signal.send((checkpoint, multiprocessing.current_process().pid,
                     operation_owner.process_owner_token()))
        signal.recv()
        raise AssertionError("Crash test resumed a stopped writer")

    with Neo4jRepository(**config) as graph, signal:
        coordinator = _open_coordinator(graph, db)
        if checkpoint == "after_prepare":
            # The atomic journal and subject inventory commit precedes this call.
            coordinator._erase_and_verify = reached_boundary
        else:
            # The real graph cascade has returned and the sidecar has yet to be purged.
            erasure_coordinator.purge_content = reached_boundary
        coordinator.erase_memory(target, caller_namespace=namespace)
        raise AssertionError("Erasure returned before the requested interruption")


def _replay_and_retry(config, db, target, namespace, control, retained, op_id, writer_token, signal):
    with Neo4jRepository(**config) as graph, signal:
        coordinator = _open_coordinator(graph, db)
        journal = coordinator.journal
        assert journal.attest_owner_death(
            op_id, attested_by="crash-test parent joined the terminated writer",
            expected_owner_token=writer_token,
        )
        token = operation_owner.new_claim_token()
        assert journal.claim_abandoned_operation(op_id, owner_token=token)
        outcome, diagnostics = coordinator.replay_prepared_row(journal.get(op_id), owner_token=token)
        assert outcome == "REPLAYED", (outcome, diagnostics)
        _assert_recovered(graph, db, target, control, retained, op_id)
        retry = coordinator.erase_memory(target, caller_namespace=namespace)
        assert retry["reason"] in {ERASED, GRAPH_ALREADY_ABSENT, NOTHING_TO_ERASE}, retry
        signal.send((outcome, retry["reason"]))


def _graph_payloads(graph, target, control):
    rows = graph.execute(
        "MATCH (n {uuid: $target}) RETURN n.uuid AS uuid, n.name AS payload "
        "UNION ALL MATCH (n {uuid: $control}) RETURN n.uuid AS uuid, n.name AS payload",
        params={"target": target, "control": control},
    )
    return [(row["uuid"], row["payload"]) for row in rows]


def _revisions(conn, target, control):
    return dict(conn.execute(
        "SELECT node_uuid, old_value FROM memory_revisions WHERE node_uuid IN (?, ?)",
        (target, control),
    ))


def _assert_recovered(graph, db, target, control, retained, op_id):
    assert _graph_payloads(graph, target, control) == [(control, retained)]
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute(
            "SELECT state, owner_token FROM graph_operations WHERE op_id = ?",
            (op_id,),
        ).fetchone() == ("COMMITTED", None)
        assert conn.execute(
            "SELECT count(*) FROM graph_operations WHERE state != 'COMMITTED'"
        ).fetchone() == (0,)
        assert conn.execute(
            "SELECT old_value, new_value FROM memory_revisions WHERE node_uuid = ?", (target,),
        ).fetchall() == [(None, None)]
        assert conn.execute(
            "SELECT old_value, new_value FROM memory_revisions WHERE node_uuid = ?", (control,),
        ).fetchall() == [(retained, retained)]
        assert conn.execute(
            "SELECT count(*) FROM erasure_subjects WHERE purged_at IS NULL"
        ).fetchone() == (0,)


@pytest.mark.parametrize("boundary", ["after_prepare", "after_graph_erase"])
def test_killed_erasure_replays_and_retry_preserves_control(test_neo4j_repo, tmp_path, boundary):
    graph = test_neo4j_repo
    config = {key: getattr(graph, key) for key in ("uri", "database", "user", "password")}
    context = multiprocessing.get_context("spawn")
    db = tmp_path / "crash-test.db"
    _open_coordinator(graph, db)
    namespace = f"forgetting-crash-{uuid4()}"
    target, control = str(uuid4()), str(uuid4())
    secret, retained = f"target marker {uuid4()}", f"retained marker {uuid4()}"
    graph.execute(
        "UNWIND $nodes AS row "
        "CREATE (:Entity {uuid: row.uuid, name: row.payload, group_id: $group, test_tag: $group})",
        params={
            "nodes": [{"uuid": target, "payload": secret}, {"uuid": control, "payload": retained}],
            "group": namespace,
        },
    )
    try:
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.executemany(
                "INSERT INTO memory_revisions "
                "(recorded_at, node_uuid, field, old_value, new_value, changed_by) "
                "VALUES ('2026-08-18T00:00:00+00:00', ?, 'content', ?, ?, 'crash-test')",
                [(target, secret, secret), (control, retained, retained)],
            )
            assert _revisions(conn, target, control) == {target: secret, control: retained}
        assert sorted(_graph_payloads(graph, target, control)) == sorted(
            [(target, secret), (control, retained)]
        )

        reader, writer = context.Pipe()
        with reader, writer:
            process = context.Process(
                target=_erase_until_boundary, args=(config, db, target, namespace, boundary, writer),
            )
            process.start()
            writer.close()
            try:
                assert reader.poll(_TIMEOUT), f"Writer did not reach {boundary}"
                reached, child_pid, child_token = reader.recv()
                assert (reached, child_pid) == (boundary, process.pid)
                assert process.is_alive()
            finally:
                if process.is_alive():
                    process.kill()
                process.join(_TIMEOUT)
            assert process.exitcode not in (None, 0)
            process.close()

        expected_graph = [(control, retained)]
        if boundary == "after_prepare":
            expected_graph.append((target, secret))
        assert sorted(_graph_payloads(graph, target, control)) == sorted(expected_graph)
        with closing(sqlite3.connect(db)) as conn, conn:
            rows = conn.execute(
                "SELECT op_id, state, request_json, owner_token FROM graph_operations "
                "WHERE operation_kind = 'EXPLICIT_ERASURE' AND target_uuid = ?",
                (target,),
            ).fetchall()
            [(op_id, state, request, writer_token)] = rows
            assert state == "PREPARED"
            assert operation_owner.same_process(writer_token, process_token=child_token)
            assert json.loads(request)["targets"] == [target]
            assert json.loads(request)["caller_namespace"] == namespace
            assert conn.execute(
                "SELECT subject_type, subject_value, purged_at FROM erasure_subjects WHERE op_id = ?",
                (op_id,),
            ).fetchall() == [("NODE_UUID", target, None)]
            assert _revisions(conn, target, control) == {target: secret, control: retained}
            # Simulate lease expiry only after verifying the writer terminated. Recovery still
            # requires positive death evidence and takes the normal guarded ownership path.
            expired = conn.execute(
                "UPDATE graph_operations SET owner_lease_expires_at = '2000-01-01T00:00:00+00:00' "
                "WHERE op_id = ? AND state = 'PREPARED' AND owner_token = ?",
                (op_id, writer_token),
            )
            assert expired.rowcount == 1

        reader, writer = context.Pipe(duplex=False)
        with reader, writer:
            process = context.Process(
                target=_replay_and_retry,
                args=(config, db, target, namespace, control, retained, op_id, writer_token, writer),
            )
            process.start()
            writer.close()
            try:
                assert reader.poll(_TIMEOUT), "Fresh process did not finish replay and retry"
                outcome, _ = reader.recv()
                assert outcome == "REPLAYED"
                process.join(_TIMEOUT)
                assert process.exitcode == 0
            finally:
                if process.is_alive():
                    process.kill()
                    process.join(_TIMEOUT)
                process.close()

        _assert_recovered(graph, db, target, control, retained, op_id)
    finally:
        graph.execute("MATCH (n {test_tag: $group}) DETACH DELETE n", params={"group": namespace})
