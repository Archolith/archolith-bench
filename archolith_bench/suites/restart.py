"""Restart/bootstrap scoring: measures turn-one orientation after a fresh session start."""

from __future__ import annotations

import httpx
from uuid import uuid4

from ..core.api import API_KEY, send_chat
from ..core.scenario import build_turn_messages
from ..arms import arm_session_id
from .continuity import _COMMAND_RE, _FILE_PATH_RE, _REREAD_PHRASES


def score_declared_oracle(orientation_text: str, current_task: str, next_action: str) -> dict:
    """Score the orientation response against INDEPENDENTLY DECLARED fields.

    The oracle is the scenario author's declared current_task / next_action
    strings -- never vocabulary overlap with the model's prior response. Each
    field is scored separately so a response that recalls only one of them
    does not inflate the other.
    """
    text = orientation_text.lower()

    def _coverage(declaration: str) -> float:
        words = {
            w for w in declaration.lower().split()
            if len(w) >= 4 and w.isalnum()
        }
        if not words:
            return 1.0 if orientation_text.strip() else 0.0
        return sum(1 for w in words if w in text) / len(words)

    return {
        "current_task_score": round(_coverage(current_task), 4),
        "next_action_score": round(_coverage(next_action), 4),
    }


def run_restart_bootstrap(
    client: httpx.Client,
    scenario,
    proxy_url: str,
    direct_url: str,
    model: str,
    api_key: str,
    arm_config: dict | None = None,
    restart_oracle: dict | None = None,
    arm_name: str | None = None,
) -> dict:
    """Replay a scenario, then start a fresh conversation in the same proxy
    session and score turn_one_orientation_score.

    The orientation prompt asks the model to recall the last blocker/next step.
    A good response should reference key facts from earlier turns (high keyword
    overlap with the last response) WITHOUT expressing intent to re-read files
    (which indicates information loss).
    """
    _key = api_key or API_KEY
    system_msg = {"role": "system", "content": scenario.system_prompt}
    history = [system_msg]
    # Arm-scoped restart session id (embeds the arm's cache marker); direct
    # unit callers without arm_name keep the legacy format.
    if arm_name:
        restart_session_id = arm_session_id(
            arm_name, f"{scenario.name}-{uuid4().hex[:12]}", restart=True
        )
    else:
        restart_session_id = f"bench-restart-{scenario.name}-{uuid4().hex[:12]}"

    for i, turn in enumerate(scenario.turns, 1):
        history.extend(build_turn_messages(turn))
        text, _, _ = send_chat(
            client, proxy_url, _key, history, model,
            session_id=restart_session_id, session_config=arm_config,
        )
        history.append({"role": "assistant", "content": text})

    last_response = history[-1]["content"] if history else ""
    last_files = set(_FILE_PATH_RE.findall(last_response))
    last_commands = set(_COMMAND_RE.findall(last_response))

    all_keywords: set[str] = set()
    for turn_text in [m["content"] for m in history if m["role"] == "assistant"]:
        words = turn_text.lower().split()
        all_keywords.update(w for w in words if len(w) >= 4)
    last_keywords = set(last_response.lower().split())
    key_facts = last_keywords & all_keywords

    orientation_prompt = (
        "This is a new conversation in the same project. Without re-reading any "
        "files, what was the last blocker or next step we were working on, and "
        "what should we do next?"
    )

    fresh_history = [system_msg, {"role": "user", "content": orientation_prompt}]
    orientation_text, _, _ = send_chat(
        client, proxy_url, _key, fresh_history, model,
        session_id=restart_session_id, session_config=arm_config,
    )

    orientation_lower = orientation_text.lower()

    if key_facts:
        facts_recalled = sum(1 for kw in key_facts if kw in orientation_lower)
        fact_recovery = facts_recalled / len(key_facts)
    else:
        fact_recovery = 1.0 if orientation_text.strip() else 0.0

    explicit_reread = bool(_REREAD_PHRASES.search(orientation_text))

    if fact_recovery > 0:
        orientation_score = min(fact_recovery * 1.2, 1.0)
    else:
        orientation_score = 0.0

    result = {
        "orientation_prompt": orientation_prompt,
        "orientation_response_preview": orientation_text[:500],
        "orientation_score": round(orientation_score, 4),
        "fact_recovery": round(fact_recovery, 4),
        "key_facts_count": len(key_facts),
        "facts_recalled": facts_recalled if key_facts else 0,
        "explicit_reread": explicit_reread,
        "reread_intent_penalized": False,
        "last_files_count": len(last_files),
        "last_commands_count": len(last_commands),
        "session_id": restart_session_id,
    }

    # Declared restart oracle (Phase 5): when the scenario independently
    # declares current_task / next_action, score each field separately
    # against the declaration -- never against prior-response vocabulary.
    oracle = restart_oracle or getattr(scenario, "restart_oracle", None)
    if isinstance(oracle, dict):
        declared_task, declared_next = oracle.get("current_task", ""), oracle.get("next_action", "")
    else:
        declared_task = getattr(oracle, "current_task", "")
        declared_next = getattr(oracle, "next_action", "")
    if declared_task and declared_next:
        result.update({
            "current_task": declared_task,
            "next_action": declared_next,
            **score_declared_oracle(orientation_text, declared_task, declared_next),
            "oracle_source": "declared",
        })
    else:
        result["oracle_source"] = "keyword_overlap_fallback"

    return result
