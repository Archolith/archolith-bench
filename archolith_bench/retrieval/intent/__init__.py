"""Intent-aware retrieval benchmark (menhir IntentOracle, Phase 4).

Falsifies "intent changes the top artifact for the right reason" with four arms
(baseline / intent_on / shuffle / no_harm) over Menhir's REAL code: the classifier
(`menhir.domain.query_intent`), role deriver (`menhir.domain.artifact_role`), affinity matrix
(`menhir.domain.intent_affinity`), IntentOracle (`menhir.services.retrieval_oracles`) and the
executor + log-space combiner. This package holds only the benchmark-side pieces: fixture
models, metrics, the validator, the runner, the optional real embedders (Menhir
`SemanticScorer` implementations) and `ForcedIntentOracle` (the shuffle-arm shim).
"""

from .forced import ForcedIntentOracle
from .models import IntentFixture, IntentMemory, IntentQuery
from .runner import IntentBenchmarkRunner
from .validate import Finding, has_errors, validate_intent_fixture

__all__ = [
    "IntentMemory", "IntentQuery", "IntentFixture",
    "ForcedIntentOracle", "IntentBenchmarkRunner",
    "Finding", "validate_intent_fixture", "has_errors",
]
