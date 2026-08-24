"""Fact probe evaluation: measure keyword recall after scenario turns."""

from __future__ import annotations

import re

import httpx

from ..core.api import (
    API_KEY,
    render_response,
    response_failure_reason,
    response_finish_reason,
    response_has_tool_calls,
    response_tool_calls,
    send_chat,
)
from ..core.scenario import Scenario

_WORD_RE = re.compile(r"[a-z0-9]+")
_THOUSANDS_SEPARATOR_RE = re.compile(r"(?<=\d),(?=\d)")


def _stem_token(token: str) -> str:
    """Small dependency-free stemmer for benchmark probe keywords.

    This is intentionally conservative: it handles common English inflections
    that caused recall undercounts (`run` vs `running`, plurals, simple past)
    without pulling in a heavy NLP dependency for the benchmark CLI.
    """
    token = token.lower()
    for suffix in ("ally", "ing", "ed", "es", "s"):
        min_len = len(suffix) + 2
        if len(token) > min_len and token.endswith(suffix):
            stem = token[: -len(suffix)]
            if len(stem) >= 3 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return stem
    return token


def _keyword_hit(
    keyword: str,
    response_text: str,
    *,
    reject_negated: bool = False,
) -> bool:
    """Return True when a probe keyword or phrase is recalled.

    Exact normalized phrase matching still wins. If that misses, compare simple
    stems for every token in the keyword phrase so inflection-only differences
    don't count as recall loss.
    """
    normalized_keyword_text = _THOUSANDS_SEPARATOR_RE.sub("", keyword.lower())
    normalized_response_text = _THOUSANDS_SEPARATOR_RE.sub("", response_text.lower())
    keyword_tokens = [_stem_token(t) for t in _WORD_RE.findall(normalized_keyword_text)]
    raw_response_tokens = _WORD_RE.findall(normalized_response_text)
    response_token_list = [_stem_token(t) for t in raw_response_tokens]
    response_tokens = set(response_token_list)
    if not keyword_tokens:
        return False

    if reject_negated:
        negations = {"not", "no", "never", "isn", "isnt", "non"}
        for keyword_token in keyword_tokens:
            positions = [
                index for index, token in enumerate(response_token_list)
                if token == keyword_token
            ]
            if positions and all(
                set(response_token_list[max(0, index - 2):index]) & negations
                for index in positions
            ):
                return False

    return all(token in response_tokens for token in keyword_tokens)


def _forbidden_phrase_hit(phrase: str, response_text: str) -> bool:
    """Match a forbidden phrase on normalized token boundaries."""
    phrase_tokens = _WORD_RE.findall(phrase.lower())
    response_tokens = _WORD_RE.findall(response_text.lower())
    if not phrase_tokens:
        return False
    width = len(phrase_tokens)
    return any(
        response_tokens[index:index + width] == phrase_tokens
        for index in range(len(response_tokens) - width + 1)
    )


def run_task_success_checks(
    checks: list,
    turn_index: int,
    arm_text: str,
    direct_text: str,
    *,
    arm_has_tool_calls: bool = False,
    direct_has_tool_calls: bool = False,
    attempt: int = 1,
) -> list[dict]:
    """Evaluate main-line task-success checks scheduled for this turn.

    Unlike fact probes (side-questions measuring recall), task-success checks
    assert that the agent's ACTUAL response still contains expected signals
    after history compression -- the quality instrument for agent-solo
    scenarios where tool-loop turns are compressed but no probe fires.
    """
    results = []
    for check in checks:
        if check.after_turn != turn_index:
            continue
        total = len(check.keywords)
        arm_hits = sum(
            1 for kw in check.keywords
            if _keyword_hit(kw, arm_text, reject_negated=True)
        )
        direct_hits = sum(
            1 for kw in check.keywords
            if _keyword_hit(kw, direct_text, reject_negated=True)
        )
        arm_forbidden = [
            phrase for phrase in check.forbidden_phrases
            if _forbidden_phrase_hit(phrase, arm_text)
        ]
        direct_forbidden = [
            phrase for phrase in check.forbidden_phrases
            if _forbidden_phrase_hit(phrase, direct_text)
        ]
        arm_evaluable = not arm_has_tool_calls
        direct_evaluable = not direct_has_tool_calls
        required_arm_ok = total > 0 and arm_hits == total
        required_direct_ok = total > 0 and direct_hits == total
        results.append({
            "after_turn": check.after_turn,
            "description": check.description,
            "attempt": attempt,
            "keywords": check.keywords,
            "total_keywords": total,
            "arm_hits": arm_hits,
            "direct_hits": direct_hits,
            "forbidden_phrases": check.forbidden_phrases,
            "arm_forbidden_hits": arm_forbidden,
            "direct_forbidden_hits": direct_forbidden,
            "arm_evaluable": arm_evaluable,
            "direct_evaluable": direct_evaluable,
            "arm_pass": required_arm_ok and not arm_forbidden if arm_evaluable else None,
            "direct_pass": required_direct_ok and not direct_forbidden if direct_evaluable else None,
        })
        status = "DEFERRED (tool call)" if not arm_evaluable else ("PASS" if results[-1]["arm_pass"] else "FAIL")
        print(f"  [task]   After turn {turn_index}: {status} -- "
              f"arm {arm_hits}/{total} vs direct {direct_hits}/{total} success signals"
              + (f" ({check.description})" if check.description else ""))
    return results


def summarize_task_success(task_results: list[dict]) -> dict:
    """Aggregate per-turn task-success check results into a summary block."""
    if not task_results:
        return {}
    # A retry is another observation of the SAME declared check, not another
    # acceptance criterion. Final correctness uses the latest attempt while
    # first-pass reliability remains visible separately.
    latest: dict[tuple, dict] = {}
    first: dict[tuple, dict] = {}
    for index, result in enumerate(task_results):
        identified = "after_turn" in result or "description" in result or "keywords" in result
        key = (
            int(result.get("after_turn", 0)),
            str(result.get("description", "")),
            tuple(result.get("keywords", ())),
            tuple(result.get("forbidden_phrases", ())),
        ) if identified else ("legacy", index)
        first.setdefault(key, result)
        latest[key] = result
    final_results = list(latest.values())
    first_results = list(first.values())
    arm_evaluated = [r for r in final_results if r.get("arm_pass") is not None]
    direct_evaluated = [r for r in final_results if r.get("direct_pass") is not None]
    arm_passed = sum(1 for r in arm_evaluated if r.get("arm_pass"))
    direct_passed = sum(1 for r in direct_evaluated if r.get("direct_pass"))
    total = len(final_results)
    arm_first = [r for r in first_results if r.get("arm_pass") is not None]
    direct_first = [r for r in first_results if r.get("direct_pass") is not None]
    return {
        "total_checks": total,
        "arm_evaluated": len(arm_evaluated),
        "direct_evaluated": len(direct_evaluated),
        "arm_passed": arm_passed,
        "direct_passed": direct_passed,
        "arm_success_rate": round(arm_passed / len(arm_evaluated), 3) if arm_evaluated else None,
        "direct_success_rate": round(direct_passed / len(direct_evaluated), 3) if direct_evaluated else None,
        "arm_first_pass_rate": round(
            sum(1 for r in arm_first if r.get("arm_pass")) / len(arm_first), 3
        ) if arm_first else None,
        "direct_first_pass_rate": round(
            sum(1 for r in direct_first if r.get("direct_pass")) / len(direct_first), 3
        ) if direct_first else None,
        "arm_recovered": sum(
            1 for key, initial in first.items()
            if initial.get("arm_pass") is False and latest[key].get("arm_pass") is True
        ),
        "direct_recovered": sum(
            1 for key, initial in first.items()
            if initial.get("direct_pass") is False and latest[key].get("direct_pass") is True
        ),
    }


def run_fact_probes(
    client: httpx.Client,
    scenario: Scenario,
    direct_history: list[dict],
    arm_history: list[dict],
    proxy_url: str,
    direct_url: str,
    model: str,
    current_turn: int,
    api_key: str = "",
    proxy_session_id: str | None = None,
    arm_config: dict | None = None,
) -> list[dict]:
    """Run fact probes after a specific turn.

    For each probe scheduled to run after current_turn, sends the probe question
    to both direct and proxy paths, counts keyword recall, and records results.

    Returns a list of probe result dicts with recall metrics for both arms.
    """
    _key = api_key or API_KEY
    results = []
    for probe in scenario.fact_probes:
        if probe.after_turn != current_turn:
            continue
        probe_msg = {"role": "user", "content": probe.question}
        direct_messages = direct_history + [probe_msg]
        direct_text, _, direct_usage = send_chat(client, direct_url, _key, direct_messages, model)
        arm_messages = arm_history + [probe_msg]
        # Read-only probing: X-Bench-Probe tells the proxy to serve this
        # request WITHOUT writing to the session (no fact extraction from the
        # probe answer), so probing cannot contaminate the very recall it
        # measures. Same session id — the probes must read the arm's context.
        arm_text, _, arm_usage = send_chat(
            client, proxy_url, _key, arm_messages, model,
            session_id=proxy_session_id, session_config=arm_config,
            probe=True,
        )
        direct_has_tools = response_has_tool_calls(direct_text, direct_usage)
        arm_has_tools = response_has_tool_calls(arm_text, arm_usage)
        direct_failure = response_failure_reason(direct_text, direct_usage)
        arm_failure = response_failure_reason(arm_text, arm_usage)
        direct_keyword_hits = {
            kw: _keyword_hit(kw, direct_text) for kw in probe.expected_keywords
        }
        arm_keyword_hits = {
            kw: _keyword_hit(kw, arm_text) for kw in probe.expected_keywords
        }
        direct_hits = sum(direct_keyword_hits.values())
        arm_hits = sum(arm_keyword_hits.values())
        total_kw = len(probe.expected_keywords)
        direct_rendered = render_response(direct_text, direct_usage)
        arm_rendered = render_response(arm_text, arm_usage)
        result = {
            "after_turn": probe.after_turn,
            "question": probe.question,
            "expected_keywords": probe.expected_keywords,
            "direct_hits": direct_hits,
            "arm_hits": arm_hits,
            "total_keywords": total_kw,
            "direct_keyword_hits": direct_keyword_hits,
            "arm_keyword_hits": arm_keyword_hits,
            "direct_response": direct_rendered,
            "arm_response": arm_rendered,
            "direct_response_preview": direct_rendered[:200],
            "arm_response_preview": arm_rendered[:200],
            "direct_has_tool_calls": direct_has_tools,
            "arm_has_tool_calls": arm_has_tools,
            "direct_tool_calls": response_tool_calls(direct_usage),
            "arm_tool_calls": response_tool_calls(arm_usage),
            "direct_finish_reason": response_finish_reason(direct_usage),
            "arm_finish_reason": response_finish_reason(arm_usage),
            "direct_failure_reason": direct_failure,
            "arm_failure_reason": arm_failure,
            "evaluable": direct_failure is None and arm_failure is None,
        }
        if result["evaluable"]:
            result["direct_recall"] = round(direct_hits / total_kw, 3) if total_kw else 0
            result["arm_recall"] = round(arm_hits / total_kw, 3) if total_kw else 0
        else:
            failures = [
                f"direct:{direct_failure}" if direct_failure else "",
                f"arm:{arm_failure}" if arm_failure else "",
            ]
            result["unevaluable_reason"] = ";".join(item for item in failures if item)
        results.append(result)
        status = "UNEVALUABLE" if not result["evaluable"] else ("PASS" if arm_hits >= direct_hits else "DEGRADED")
        print(f"  [probe]  After turn {current_turn}: {status} -- "
              f"arm {arm_hits}/{total_kw} vs direct {direct_hits}/{total_kw} keywords recalled")
    return results
