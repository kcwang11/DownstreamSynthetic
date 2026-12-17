"""Locate immutable historical source files after the requested code cleanup."""
import hashlib
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]


def resolve_saved_source(path, expected_sha256):
    original = Path(path)
    if not original.is_absolute():
        original = WORKSPACE / original
    if original.is_file() and hashlib.sha256(original.read_bytes()).hexdigest() == expected_sha256:
        return original
    relative = original.resolve().relative_to(WORKSPACE)
    for candidate in [WORKSPACE / "deprecated/code" / relative]:
        if candidate.is_file() and hashlib.sha256(candidate.read_bytes()).hexdigest() == expected_sha256:
            return candidate
    raise ValueError(f"Saved source hash no longer matches either original or archived file: {path}")
