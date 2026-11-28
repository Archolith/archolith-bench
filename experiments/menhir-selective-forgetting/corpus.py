"""Load story fixtures separately from their evaluator-only keys."""

import hashlib
import json
from pathlib import Path


FIXTURES = Path(__file__).resolve().with_name("fixtures")
SPLITS = ("dev", "holdout")


def _story_paths(split):
    if split is not None and split not in SPLITS:
        raise ValueError(f"Unknown corpus split {split!r}. Expected one of {SPLITS}.")
    for name in SPLITS if split is None else (split,):
        yield from sorted((FIXTURES / name).glob("*.json"))


def load_corpus(split=None):
    """Return stories in deterministic split and filename order, without loading keys."""
    return [json.loads(path.read_text(encoding="utf-8")) for path in _story_paths(split)]


def load_key(story_id):
    """Read the before and after probe judgments for a story."""
    if not story_id or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-" for char in story_id):
        raise ValueError(f"Invalid story identifier {story_id!r}.")
    path = FIXTURES / "keys" / f"{story_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def corpus_hash(split=None):
    """Fingerprint the parsed stories, answer keys and author notes in this split."""
    digest = hashlib.sha256()
    for story_path in _story_paths(split):
        contents = {
            "path": story_path.relative_to(FIXTURES).as_posix(),
            "story": json.loads(story_path.read_text(encoding="utf-8")),
            "key": load_key(story_path.stem),
            "note": (FIXTURES / "notes" / story_path.with_suffix(".md").name).read_text(
                encoding="utf-8"
            ),
        }
        encoded = json.dumps(contents, ensure_ascii=False, sort_keys=True).encode("utf-8")
        digest.update(encoded + b"\n")
    return digest.hexdigest()
