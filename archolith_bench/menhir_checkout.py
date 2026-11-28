"""Menhir-checkout loading helpers kept from the removed bucket-1 modules (#57)."""

from __future__ import annotations

import importlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable


class CaptureError(ValueError):
    """Raised when an input capture or sidecar cannot be measured safely."""


class PanelError(ValueError):
    """Raised when a panel or Menhir result cannot be evaluated safely."""


@dataclass(frozen=True)
class PanelMenhirApi:
    extractor_type: type
    compose: Callable[..., Any]
    ground_span: Callable[[str, str], tuple[int, int] | None]
    validate_value: Callable[[str, str, Any], None]
    normalize_when: Callable[[dict[str, Any]], tuple[bool, str | None]]
    normalize_scalar: Callable[[Any], str]
    normalize_identity_text: Callable[[str | None], str]
    relation_types: frozenset[str]
    value_kinds: frozenset[str]
    operations: frozenset[str]
    structural_reason_codes: frozenset[str]
    composer_version: str


def _valid_menhir_source(root: Path) -> bool:
    return (root / "src" / "menhir" / "services" / "typed_scalar_rules.py").is_file()


def resolve_menhir_root(value: str | Path | None = None) -> Path:
    """Resolve an explicit Menhir root, or one unambiguous local ``../menhir`` sibling."""
    if value is not None:
        root = Path(value).expanduser().resolve()
        if not _valid_menhir_source(root):
            raise CaptureError(
                f"Menhir root {root} is invalid; expected src/menhir/services/typed_scalar_rules.py"
            )
        return root

    candidates = {
        candidate.resolve()
        for candidate in (
            Path.cwd() / "menhir",
            Path.cwd().parent / "menhir",
            Path(__file__).resolve().parents[1].parent / "menhir",
        )
        if _valid_menhir_source(candidate)
    }
    if len(candidates) == 1:
        return next(iter(candidates))
    if not candidates:
        raise CaptureError(
            "could not find an unambiguous local Menhir sibling; pass --menhir-root "
            "C:\\path\\to\\menhir"
        )
    raise CaptureError(
        "multiple local Menhir roots were found; pass --menhir-root explicitly: "
        + ", ".join(str(candidate) for candidate in sorted(candidates))
    )


def _validate_menhir_import_identity(root: Path, modules: Iterable[Any]) -> None:
    source_path = (root / "src").resolve()
    for module in modules:
        module_name = getattr(module, "__name__", "<unnamed module>")
        module_path = getattr(module, "__file__", None)
        if module_path is None:
            raise CaptureError(
                f"Menhir import identity mismatch: selected root {root}; "
                f"{module_name} has no __file__"
            )
        resolved_module_path = Path(module_path).resolve()
        if not resolved_module_path.is_relative_to(source_path):
            raise CaptureError(
                f"Menhir import identity mismatch: selected root {root}; "
                f"{module_name} imported from {resolved_module_path}"
            )


def _git_metadata(root: Path, expected_commit: str | None) -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip()

    commit = run("rev-parse", "HEAD")
    if expected_commit is not None:
        expected = expected_commit.strip()
        if not expected:
            raise CaptureError("expected Menhir commit must not be blank")
        if commit != expected:
            actual = commit or "unavailable"
            raise CaptureError(f"Menhir commit drift: expected {expected}, found {actual}")
    status = run("status", "--porcelain", "--untracked-files=all")
    return {
        "root": str(root),
        "commit": commit,
        "dirty": None if status is None else bool(status),
        "state": "unavailable" if commit is None or status is None else ("dirty" if status else "clean"),
        "expected_commit_checked": expected_commit is not None,
    }


def load_panel_menhir_api(menhir_root: str | Path) -> PanelMenhirApi:
    """Load the selected checkout's real deterministic and structural scalar contracts."""
    try:
        root = resolve_menhir_root(menhir_root)
    except CaptureError as exc:
        raise PanelError(str(exc)) from exc
    source_root = str(root / "src")
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    try:
        identity = importlib.import_module("menhir.domain.scalar_identity")
        typed = importlib.import_module("menhir.domain.typed_assertion")
        rules = importlib.import_module("menhir.services.typed_scalar_rules")
        composition = importlib.import_module("menhir.services.compositional_scalar_identity")
        extractor = importlib.import_module("menhir.services.deterministic_scalar_extractor")
        composer = importlib.import_module("menhir.services.structural_scalar_composer")
        modules = (identity, typed, rules, composition, extractor, composer)
        _validate_menhir_import_identity(root, modules)
        return PanelMenhirApi(
            extractor_type=extractor.DeterministicScalarExtractor,
            compose=composer.compose_structural_scalar_identity,
            ground_span=rules._ground_span,
            validate_value=typed.validate_value,
            normalize_when=rules._normalize_when,
            normalize_scalar=typed.normalize_scalar,
            normalize_identity_text=composition._normalized_text,
            relation_types=frozenset(identity.RELATION_TYPES),
            value_kinds=frozenset(typed.VALUE_KINDS),
            operations=frozenset(typed.OPERATIONS),
            structural_reason_codes=frozenset(composer.STRUCTURAL_REASON_CODES),
            composer_version=str(composer.STRUCTURAL_COMPOSER_VERSION),
        )
    except (ImportError, AttributeError) as exc:
        raise PanelError(
            f"could not load the required Menhir scalar APIs from {root}: {exc}"
        ) from exc
