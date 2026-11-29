"""Test doubles for the Menhir clients. Test plumbing only: these are NOT Menhir and must never
be imported from a benchmark run path (a benchmark runs the real product code)."""

from __future__ import annotations

import uuid
from typing import Any


def canned_answer_send_chat(client, base_url, api_key, messages, model, **kwargs):  # noqa: ANN001
    """Stand-in for core.api.send_chat that always answers "A" (tests only, never a run path)."""
    prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4
    usage = {"prompt_tokens": max(1, prompt_tokens), "completion_tokens": 1}
    return "A", 0.0, usage


def install_canned_send(monkeypatch) -> None:  # noqa: ANN001
    """Make an in-process `cli.main(["harness", ...])` call the canned send and skip proxy admin calls."""
    from archolith_bench import cli
    from archolith_bench.core import ab

    monkeypatch.setattr(cli, "send_chat", canned_answer_send_chat)
    monkeypatch.setattr(ab, "apply_arm_config", lambda *a, **k: None)


class StubMenhirClient:
    """In-memory menhir stub for offline, deterministic testing."""

    def __init__(self) -> None:
        """Initialize empty group storage."""
        self._groups: dict[str, list[str]] = {}

    def new_group(self) -> str:
        """Return a fresh isolated namespace id."""
        return uuid.uuid4().hex

    def record_turn_evidence(self, namespace: str, text: str, **_: Any) -> dict[str, Any]:
        """Record a grounding turn (returns a fake turn_id the ingest can cite)."""
        return {
            "turn_id": uuid.uuid4().hex,
            "created": True,
            "recorded_at": "stub",
        }

    def ingest(
        self,
        group_id: str,
        role: str,
        content: str,
        *,
        occurred_at: str | None = None,
        session_id: str | None = None,
        source: str | None = None,
        diff: str | None = None,
        wait: bool = True,
        flagged: bool = False,
        bootstrap_scope: str | None = None,
        turn_evidence_uuid: str | None = None,
        idempotency_key: str | None = None,
        memory_role: str | None = None,
        store_only: bool = False,
    ) -> None:
        """Append a formatted snippet to the group's list."""
        if not content:
            return
        if group_id not in self._groups:
            self._groups[group_id] = []
        self._groups[group_id].append(f"{role}: {content}")

    def recall(
        self, group_id: str, query: str, limit: int = 10, *, counted_verdict_limit: int | None = None
    ) -> list[str]:
        """
        Return up to `limit` snippets for the group, ranked by word-token overlap.

        Snippets sharing the most lowercased word-tokens with the query come first
        (ties broken by insertion order), followed by remaining snippets in insertion order.
        If the group is unknown, return [].
        """
        if group_id not in self._groups:
            return []

        snippets = self._groups[group_id]
        query_tokens = set(query.lower().split())

        def score_snippet(indexed_snippet: tuple[int, str]) -> tuple[int, int]:
            """Return (negative overlap count, insertion index) for sorting."""
            index, snippet = indexed_snippet
            snippet_tokens = set(snippet.lower().split())
            overlap = len(query_tokens & snippet_tokens)
            return (-overlap, index)

        ranked = sorted(enumerate(snippets), key=score_snippet)
        return [snippet for _, snippet in ranked[:limit]]

    def reset(self, group_id: str) -> None:
        """Delete the group's entry if present."""
        self._groups.pop(group_id, None)


class StubPhase3Client:
    """Deterministic in-memory Phase 3 backend — a NETWORK-FREE stand-in for CI smoke.

    Models the HAPPY menhir consumer (F1 semantic-family voting + F2 unique-target corrections)
    so the whole driver + scenario suite + report path runs without a live menhir or Neo4j. It
    is NOT a substitute for the live benchmark (it cannot reveal server-side extraction defects
    or the fold-SUM stochasticity) — it exists so `--offline` smoke can guard the harness itself.

    Per-namespace it tracks posted prompts + a dirty/watermark bit, then batch-re-folds every
    prompt into counter Views on each `fetch_views` (idempotent). Corrections bind to the UNIQUE
    value-matching View, abstaining when >1 matches. Recognizes the exact fixture prompt strings.
    """

    def __init__(self) -> None:
        """Initialize empty per-namespace post + dirty state."""
        self._posts: dict[str, list[str]] = {}
        self._dirty: dict[str, bool] = {}

    def new_group(self) -> str:
        """Return a fresh isolated namespace id."""
        return uuid.uuid4().hex

    def reset_phase3(self, namespace: str) -> dict[str, Any]:
        """Drop all state for the namespace."""
        n = len(self._posts.get(namespace, []))
        self._posts.pop(namespace, None)
        self._dirty.pop(namespace, None)
        return {"namespace": namespace, "nodes_deleted": n, "turn_evidence_deleted": n}

    def post_turn_evidence(self, namespace: str, text: str, *, role: str = "user",
                           declarant: str = "user", triage_reason=None, turn_key=None,
                           **_: Any) -> dict[str, Any]:
        """Record a candidate turn and mark the namespace dirty (new evidence to consolidate)."""
        self._posts.setdefault(namespace, []).append(text)
        self._dirty[namespace] = True
        return {"turn_id": uuid.uuid4().hex, "created": True, "recorded_at": "stub"}

    def phase3_status(self, namespace: str) -> dict[str, Any]:
        """Report the dirty bit + evidence count."""
        return {
            "namespace": namespace,
            "dirty": bool(self._dirty.get(namespace)),
            "turn_evidence": len(self._posts.get(namespace, [])),
        }

    def run_phase3(self, namespace: str, *, k: int = 3, source: str = "perception") -> dict[str, Any]:
        """Consolidate: clear the dirty bit (watermark debounce) and report derived counts."""
        selected = bool(self._dirty.get(namespace))
        self._dirty[namespace] = False
        views = self._build_views(namespace)
        return {
            "namespace": namespace,
            "phase3_selected": selected,
            "dirty_after": False,
            "namespaces_dirty": 1 if selected else 0,
            "namespaces_processed": 1,
            "views_written": len(views),
            "abstained": 0,
            "corrections_applied": self._corrections_applied(namespace),
            "llm_calls": 0,
        }

    def fetch_views(self, namespace: str, *, limit: int = 100) -> dict[str, Any]:
        """Return current counter Views (batch re-fold; idempotent) + empty receipts."""
        views = self._build_views(namespace)
        return {"namespace": namespace, "count": len(views), "views": views, "receipts": []}

    def recall(
        self, namespace: str, query: str, limit: int = 10, *, counted_verdict_limit: int | None = None
    ) -> list[str]:
        """Return one snippet per current View (so recall_after > recall_before once Views exist)."""
        return [f"{v['subject']} {v['counter']} {v['value']}" for v in self._build_views(namespace)]

    def close(self) -> None:
        """No-op (in-memory)."""

    # ---- deterministic consolidation model ---------------------------------------------------

    def _measures(self, prompt: str) -> list[tuple[str, str, float]]:
        """(subject, counter, value) a prompt yields — matches the core + scenario fixture strings."""
        p = prompt.lower()
        if "movies" in p and "watch list" in p:
            return [("movies", "movies_watchlist", 25.0)]
        if "books" in p and "this year" in p:
            return [("books", "books_read", 25.0)]
        if "50 dollars and 75 dollars" in p:
            return [("bike", "bike_spend", 125.0)]
        if "one bike for $50" in p:
            return [("bike", "bike_spend", 125.0)]
        if "2 bikes for $125" in p:  # count and SUM do not merge (reducer is identity)
            return [("bike", "bikes_count", 2.0), ("bike", "bike_spend", 125.0)]
        return []

    def _correction(self, prompt: str) -> tuple[float, float] | None:
        p = prompt.lower()
        # mirrors menhir's correction_resolver connectives (the happy consumer): the "X, not Y" and
        # "not X anymore, it is Y" forms, plus the consumer-quality-pack additions (arrow "X -> Y" and
        # reverse "to Y from X"). Value-match against an existing View is still the real target guard.
        if "20, not 25" in p or "not 25 anymore, it is 20" in p:
            return (25.0, 20.0)
        if "25 -> 20" in p or "25 --> 20" in p or "to 20 from 25" in p:
            return (25.0, 20.0)
        return None

    def _fold(self, namespace: str) -> tuple[dict[str, dict], int]:
        views: dict[str, dict] = {}
        corrections: list[tuple[float, float]] = []
        for prompt in self._posts.get(namespace, []):
            for subject, counter, value in self._measures(prompt):
                views[counter] = {"subject": subject, "counter": counter, "value": value,
                                  "current": True, "history": [], "superseded": []}
            corr = self._correction(prompt)
            if corr:
                corrections.append(corr)
        applied = 0
        for old, new in corrections:
            matches = [v for v in views.values() if v["value"] == old]
            if len(matches) == 1:  # unique target -> supersede; else abstain
                v = matches[0]
                v["superseded"] = [{"value": old, "current": False,
                                    "valid_at": "t1", "expired_at": "t2"}]
                v["value"] = new
                applied += 1
        return views, applied

    def _build_views(self, namespace: str) -> list[dict[str, Any]]:
        return list(self._fold(namespace)[0].values())

    def _corrections_applied(self, namespace: str) -> int:
        return self._fold(namespace)[1]


class StubScalarStateClient:
    """Deterministic in-memory ScalarStateView backend -- a NETWORK-FREE stand-in for CI smoke.

    Implements BOTH roles the `run_scalar_state` driver needs (ingest client + bolt reader) so the
    whole harness -- driver, invariant validators, reporter -- runs without a live menhir, a real LLM,
    or Neo4j. It models the HAPPY Piece C consumer: it recognizes the default fixture prompts, and on
    read folds them into current `scalar_state` Views + a durable `:TypedAssertion` log (tier `agent`,
    one current View per slot, correct namespace). The no-entity prompt becomes a pending `unbound:`
    advisory; the non-scalar control produces nothing.

    It is NOT a substitute for the live benchmark -- it cannot reveal real LLM perception defects,
    binding races, or scheduler timing -- it exists so `--offline` smoke can guard the harness itself.
    """

    # prompt-substring -> (value_kind, value, ss_unit, subject_display, ss_attribute)
    # Models the CORRECT consumer of the fixture contract: 7 eligible positive Views only. The two
    # NEGATIVE CONTROLS are deliberately NOT recognized -- "I paid $250" is a one-off event (no standing
    # money View) and "my car is red" is a possessed object that must not bind to self (no self View) --
    # so the happy-path stub leaves both un-materialized, exactly as a correct perceiver would.
    _RECOGNIZERS: list[tuple[str, str, Any, str | None, str, str]] = [
        ("37 rare coins", "count", 37.0, None, "coins", "coin_count"),
        ("180 centimeters", "measurement", 180.0, "cm", "height", "height_measurement"),
        ("45 minutes", "duration", 2700.0, "seconds", "commute", "commute_duration"),
        ("gym 3 times a week", "frequency", 3.0, "per_week", "gym", "gym_frequency"),
        ("7:30", "clock_time", "07:30", None, "wake up", "wake_time"),
        ("day off is wednesday", "weekday", "Wednesday", None, "day off", "day_off_weekday"),
        ("finished reading dune", "boolean", True, None, "Dune", "dune_finished"),
    ]
    _ADVISORY_MARKER = "there are 12 of them"  # no uniquely-resolvable subject
    _NONSCALAR_MARKER = "went for a walk"  # a one-off happening, not a current property

    def __init__(self) -> None:
        """Initialize empty per-namespace ingest state."""
        self._episodes: dict[str, list[str]] = {}

    # ---- ingest-client role ------------------------------------------------------------------

    def new_group(self) -> str:
        """Return a fresh isolated namespace id."""
        return uuid.uuid4().hex

    def record_turn_evidence(self, namespace: str, text: str, **kwargs: Any) -> dict[str, Any]:
        """Record a grounding turn (returns a fake turn_id the ingest can cite)."""
        return {
            "turn_id": uuid.uuid4().hex,
            "created": True,
            "recorded_at": "stub",
            "occurred_at": kwargs.get("occurred_at"),
        }

    def ingest(self, group_id: str, role: str, content: str, **_: Any) -> None:
        """Store the ingested episode body for later folding."""
        if content:
            self._episodes.setdefault(group_id, []).append(content)

    def reset(self, group_id: str) -> None:
        """Drop all state for the namespace."""
        self._episodes.pop(group_id, None)

    def close(self) -> None:
        """No-op (in-memory)."""

    # ---- bolt-reader role --------------------------------------------------------------------

    def _recognize(self, namespace: str) -> list[dict[str, Any]]:
        """Fold the ingested prompts into (kind, value, subject) recognitions for this namespace."""
        out: list[dict[str, Any]] = []
        for prompt in self._episodes.get(namespace, []):
            p = prompt.lower()
            for marker, kind, value, unit, subject, attribute in self._RECOGNIZERS:
                if marker in p:
                    out.append({
                        "subject_uuid": f"stub-{attribute}",
                        "subject_display": subject,
                        "attribute": attribute,
                        "value_kind": kind,
                        "value": value,
                        "ss_unit": unit,
                    })
                    break
        return out

    def read_typed_assertions(self, namespace: str) -> list[dict[str, Any]]:
        """Current `:TypedAssertion` rows (perception tier is always `agent`) + the advisory row."""
        rows: list[dict[str, Any]] = []
        for r in self._recognize(namespace):
            rows.append({
                "subject_uuid": r["subject_uuid"],
                "subject_display": r["subject_display"],
                "attribute": r["attribute"],
                "value_kind": r["value_kind"],
                "value": r["value"],
                "evidence_tier": "agent",
                "binding_pending": False,
                "source_key": f"stub:{r['attribute']}",
            })
        return rows

    def read_scalar_state_views(self, namespace: str) -> list[dict[str, Any]]:
        """Current materialized `scalar_state` Views -- one per recognized slot in this namespace."""
        if namespace == "default":
            return []  # the stub never leaks to the default silo
        views: list[dict[str, Any]] = []
        for r in self._recognize(namespace):
            views.append({
                "subject_uuid": r["subject_uuid"],
                "ss_attribute": r["attribute"],
                "ss_kind": r["value_kind"],
                "ss_unit": r["ss_unit"],
                "value": r["value"],
                "group_id": namespace,
                "view_key": f"{namespace}:{r['subject_uuid']}:{r['attribute']}",
            })
        return views

    def read_pending_advisories(self, namespace: str) -> list[dict[str, Any]]:
        """The no-entity prompt surfaces as a pending `unbound:` advisory."""
        advisories: list[dict[str, Any]] = []
        for prompt in self._episodes.get(namespace, []):
            if self._ADVISORY_MARKER in prompt.lower():
                advisories.append({
                    "subject_display": "unbound:stub-advisory",
                    "source_key": "stub:advisory",
                    "attribute": "unknown_count",
                    "value_kind": "count",
                    "value": 12.0,
                })
        return advisories


class StubPhaseDClient:
    """Network-free stand-in implementing BOTH roles (recall client + View reader) for CI smoke.

    Models the CORRECT consumer: on read it exposes the current Views (current value per slot) and a
    baseline recall that returns BOTH the stale and current sentences for a slot (so baseline is
    ambiguous -- the realistic pre-View state the View-aware path is meant to disambiguate). Historical
    and no-View controls behave correctly (no current View wrongly applied)."""

    # slot_attribute -> (ss_kind, current ss_value)
    _VIEWS: dict[str, tuple[str, Any]] = {
        "owned": ("count", "37"),
        "wake_time": ("clock_time", "07:30"),
        "day_off": ("weekday", "Wednesday"),
    }
    # slot_attribute -> baseline snippets a live recall would surface (stale + current, ambiguous)
    _BASELINE: dict[str, list[str]] = {
        "owned": ["A while ago I owned 20 rare coins.", "I own 37 rare coins."],
        "wake_time": ["I used to wake up at 9:00 every morning.", "I wake up at 7:30 every morning."],
        "day_off": ["My day off used to be Monday.", "My day off is Wednesday."],
        "mood": [],  # no-View control: nothing ingested
        # expired control: baseline still surfaces the past residence, but the correct consumer holds
        # NO current residence View (it was expired), so view-aware must NOT answer "Dallas".
        "residence": ["I used to live in Dallas."],
    }

    def __init__(self) -> None:
        self._episodes: dict[str, list[str]] = {}

    # ---- recall-client role ----
    def record_turn_evidence(self, namespace: str, text: str, **_: Any) -> dict[str, Any]:
        return {"turn_id": "stub", "created": True}

    def ingest(self, group_id: str, role: str, content: str, **_: Any) -> None:
        if content:
            self._episodes.setdefault(group_id, []).append(content)

    def recall(self, group_id: str, query: str, limit: int = 10) -> list[str]:
        q = query.lower()
        for attr, snippets in self._BASELINE.items():
            key = attr.replace("_", " ")
            if (key in q or (attr == "owned" and "coin" in q) or (attr == "day_off" and "day off" in q)
                    or (attr == "residence" and "live" in q)):
                return list(snippets)[:limit]
        return []

    def reset(self, group_id: str) -> None:
        self._episodes.pop(group_id, None)

    def close(self) -> None:
        pass

    # ---- view-reader role ----
    def read_scalar_views(self, namespace: str) -> list[dict[str, Any]]:
        return [
            {"subject_uuid": "stub-self", "ss_attribute": attr, "ss_kind": kind,
             "ss_value": val, "ss_display": val, "view_value": 0.0}
            for attr, (kind, val) in self._VIEWS.items()
        ]

    def read_assertions(self, namespace: str) -> list[dict[str, Any]]:
        return [
            {"subject_uuid": "stub-self", "subject_display": "user", "attribute": attr,
             "value_kind": kind, "value": val, "binding_pending": False}
            for attr, (kind, val) in self._VIEWS.items()
        ]
