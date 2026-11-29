"""R2 facet ladder (menhir R2), measured against Menhir's real facet mechanism.

The facet index, meet-point reranker, facet vocabulary and facet derivation are Menhir's
own pure-domain code (`menhir.domain.facets`, `menhir.domain.facet_derivation`); this
package holds only benchmark-side pieces:
- `models`     -- fixture loaders (`Memory`, `Query`, `FacetFixture`) over Menhir's `MemoryFacetSet`.
- `baselines`  -- labelled non-Menhir comparators: BM25, embedding seam, RRF fusion.
- `metrics`    -- recall@k / precision@k / MRR / NDCG / stale-hit / wrong-scope / ...
- `runner`     -- condition ladder over a fixture; gold / extracted / hybrid facet modes.
- `validate`, `anchor_noise` -- fixture validation and anchor-noise corpus transform.

Importing this package requires `menhir` on the path (see `core.menhir_source.ensure_menhir_importable`).
"""

from __future__ import annotations

from .models import (
    ALL_FACETS,
    SCALAR_FACETS,
    SCOPE_FACETS,
    SET_FACETS,
    STALE_BUCKETS,
    TEMPORAL_FACETS,
    FacetFixture,
    Memory,
    MemoryFacetSet,
    Query,
)

__all__ = [
    "ALL_FACETS",
    "SCALAR_FACETS",
    "SCOPE_FACETS",
    "SET_FACETS",
    "STALE_BUCKETS",
    "TEMPORAL_FACETS",
    "FacetFixture",
    "Memory",
    "MemoryFacetSet",
    "Query",
]
