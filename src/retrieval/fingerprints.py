"""File fingerprints used to invalidate retrieval indexes safely."""

from __future__ import annotations

import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def _manifest_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: str | Path, compute_hash: bool = False) -> dict:
    """Return a cheap stat-based fingerprint, optionally with content hash."""
    resolved = resolve_path(path)
    stat = resolved.stat()
    payload = {
        "path": _manifest_path(resolved),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if compute_hash:
        payload["sha256"] = sha256_file(resolved)
    return payload


def checkpoint_fingerprint(path: str | Path) -> dict:
    """Checkpoint identity is content-based, so changing weights invalidates the index."""
    return file_fingerprint(path, compute_hash=True)


def fingerprint_matches(path: str | Path, expected: dict) -> tuple[bool, str | None]:
    """Compare a stored fingerprint with the current file state."""
    resolved = resolve_path(path)
    if not resolved.exists():
        return False, f"file is missing: {resolved}"
    stat = resolved.stat()
    if int(expected.get("size", -1)) != int(stat.st_size):
        return False, f"file size changed: {resolved}"
    if int(expected.get("mtime_ns", -1)) != int(stat.st_mtime_ns):
        return False, f"file modification time changed: {resolved}"
    expected_hash = expected.get("sha256")
    if expected_hash is not None:
        current_hash = sha256_file(resolved)
        if current_hash != expected_hash:
            return False, (
                f"file content changed: {resolved} "
                f"(expected sha256 {expected_hash[:12]}..., got {current_hash[:12]}...)"
            )
    return True, None
