"""Experiment arm registry for archolith-bench.

Arms isolate each layer's contribution through named configurations
that map to proxy /admin/config overrides.

| Arm                | Filter (L0-L2) | Proxy assembly (L4)            | What it proves            |
|--------------------|-----------------|---------------------------------|---------------------------|
| direct             | off             | off                             | Baseline                  |
| filter_only        | on              | off                             | Filter token savings      |
| proxy_only         | off             | on (baseline compression)      | Context engine no filter  |
| proxy_plus_filter  | on              | on (filter as engine)          | Full-stack experimental   |
| proxy_plus_filter_phase1 | on         | on + frozen prefix             | Phase 1 cache behavior    |
| proxy_typed_state  | on              | on + typed work state           | Typed state continuity    |
| proxy_state_snippets| on             | on + exact snippet injection    | Snippet continuity        |
| proxy_plus_filter_dual_lane | on      | on + dual-lane delivery         | Dual-lane Phase 4         |
| proxy_plus_filter_append_epoch | on   | on + append-only epochs         | Epoch Phase 5             |
"""

from __future__ import annotations


DEEPSEEK_NO_TOOLS_INSTRUCTION = (
    "This is a read-only evaluation. No tools are available. "
    "All file and command outputs needed for the task are already included "
    "in the conversation. Respond with plain text, markdown, and code blocks only. "
    "If asked to inspect a file whose contents were not supplied, state that you "
    "cannot access it and ask for the relevant contents; never invent file contents. "
    "Do not request or invoke tools, emit function invocations or DSML markup, "
    "or use any other special invocation syntax in your response."
)


ARM_DEFINITIONS = {
    "direct": {
        "label": "Direct (baseline)",
        "filter_enabled": False,
        "proxy_enabled": False,
        "config_overrides": {},
    },
    "filter_only": {
        "label": "Filter only",
        "filter_enabled": True,
        "proxy_enabled": False,
        "config_overrides": {},
    },
    "proxy_only": {
        "label": "Proxy only (baseline assembly)",
        "filter_enabled": False,
        "proxy_enabled": True,
        "config_overrides": {
            "filter_enabled": False,
        },
    },
    "proxy_plus_filter": {
        "label": "Proxy + filter (full stack)",
        "filter_enabled": True,
        "proxy_enabled": True,
        "config_overrides": {
            "filter_enabled": True,
        },
    },
    "proxy_plus_filter_phase1": {
        "label": "Proxy + filter + Phase 1 frozen prefix",
        "filter_enabled": True,
        "proxy_enabled": True,
        "config_overrides": {
            "filter_enabled": True,
            "assembler_freeze_prefix": True,
            "assembler_freeze_turn": 1,
        },
    },
    "proxy_plus_filter_phase2": {
        # filter_enabled CANNOT be enabled via X-Session-Config: the proxy
        # SESSION_CONFIG_DENYLIST rejects it (config/constants.py). This arm
        # therefore REQUIRES the proxy process to run with FILTER_ENABLED=true
        # in its environment — verify effective settings via GET /admin/config
        # before any measured run.
        "label": "Proxy + filter + Phase 2 append-only",
        "filter_enabled": True,
        "proxy_enabled": True,
        "config_overrides": {
            # Non-denied keys only; assembler flags are session-allowed.
            "assembler_freeze_prefix": True,
            "assembler_freeze_turn": 1,
            "assembler_append_only": True,
        },
    },
    "proxy_typed_state": {
        "label": "Proxy + typed state",
        "filter_enabled": True,
        "proxy_enabled": True,
        "config_overrides": {
            "filter_enabled": True,
            "assembly_mode": "typed_state",
        },
    },
    "proxy_state_snippets": {
        "label": "Proxy + state snippets",
        "filter_enabled": True,
        "proxy_enabled": True,
        "config_overrides": {
            "filter_enabled": True,
            "assembly_mode": "state_snippets",
        },
    },
    "proxy_plus_filter_dual_lane": {
        # filter_enabled is NOT a session override: the proxy
        # SESSION_CONFIG_DENYLIST rejects it (see proxy_plus_filter_phase2).
        # This arm REQUIRES the proxy process to run with FILTER_ENABLED=true;
        # verify_arm_treatment checks the effective config before paid calls.
        "label": "Proxy + filter dual-lane (Phase 4)",
        "filter_enabled": True,
        "proxy_enabled": True,
        "config_overrides": {
            # Enable the accepted dual-lane system...
            "context_block_mode": "auto",
            "turn_relevant_context_enabled": True,
            "history_shaping_enabled": True,
            # ...and explicitly disable the superseded delivery path.
            "assembler_freeze_prefix": False,
            "assembler_append_only": False,
        },
    },
    "proxy_plus_filter_append_epoch": {
        # filter_enabled is denylisted in X-Session-Config (see dual_lane arm):
        # this arm REQUIRES the proxy process to run with FILTER_ENABLED=true;
        # verify_arm_treatment checks the effective config before paid calls.
        "label": "Proxy + filter append-only epochs (Phase 5)",
        "filter_enabled": True,
        "proxy_enabled": True,
        # Stable per-arm cache marker: deterministic tag embedded in session
        # ids so offline evidence can attribute traces to this exact arm
        # without ambiguity across runs.
        "cache_marker": "epoch-p5",
        "no_tools_instruction": DEEPSEEK_NO_TOOLS_INSTRUCTION,
        "config_overrides": {
            # Enable the accepted append-only epoch system (requires a
            # non-off context_block_mode and max_prompt_tokens > 0).
            "append_only_epochs_enabled": True,
            "context_block_mode": "auto",
            "turn_relevant_context_enabled": True,
            # History shaping rewrites prior turns, which is incompatible with
            # append-only epochs; keep it off so prefixes stay byte-stable.
            "history_shaping_enabled": False,
            "context_epoch_max_prompt_tokens": 60000,
            "context_capsule_max_tokens": 512,
            "context_epoch_stale_fraction": 0.35,
            # Explicitly disable superseded delivery paths.
            "assembler_freeze_prefix": False,
            "assembler_append_only": False,
        },
    },
}


ARMS = dict(ARM_DEFINITIONS)

PROXY_FAMILY_ARMS = [k for k in ARMS if ARMS[k]["proxy_enabled"]]


def arm_initial_system_messages(
    arm_name: str, base_prompt: str, model: str,
) -> tuple[dict, dict]:
    """Paired direct/treatment system messages with equal, isolated cache shape."""
    arm = ARM_DEFINITIONS[arm_name]
    common = base_prompt
    instruction = arm.get("no_tools_instruction", "")
    if instruction and "deepseek" in model.lower() and instruction not in common:
        common = f"{common}\n\n{instruction}"
    marker = arm.get("cache_marker")
    if not marker:
        message = {"role": "system", "content": common}
        return dict(message), dict(message)
    direct = f"{common}\n\n[ARCHOLITH CACHE ARM {marker} A]"
    treatment = f"{common}\n\n[ARCHOLITH CACHE ARM {marker} B]"
    return (
        {"role": "system", "content": direct},
        {"role": "system", "content": treatment},
    )


def arm_session_id(arm_name: str, suffix: str, *, restart: bool = False) -> str:
    """Deterministically embed the arm's cache marker in a proxy session id.

    Normal sessions: ``bench-<arm>[-<marker>]-<suffix>``; restart sessions add
    a ``restart`` segment so the two stay separated while remaining attributable
    to the same arm. Direct/treatment prompts and tool envelopes are untouched.
    """
    marker = ARM_DEFINITIONS[arm_name].get("cache_marker")
    parts = ["bench", arm_name]
    if marker:
        parts.append(str(marker))
    if restart:
        parts.append("restart")
    parts.append(suffix)
    return "-".join(parts)
