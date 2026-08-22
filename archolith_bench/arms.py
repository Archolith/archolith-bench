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
"""

from __future__ import annotations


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
}


ARMS = dict(ARM_DEFINITIONS)

PROXY_FAMILY_ARMS = [k for k in ARMS if ARMS[k]["proxy_enabled"]]
