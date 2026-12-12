"""Cache manifests: make an expensive artifact provably current (PITFALLS P-04).

FinBERT encoding takes hours.  If the text extraction changes and the cache is not
rebuilt, every downstream experiment silently reads stale features and nothing looks
wrong -- the ICs just quietly stop matching reality.

So every cache entry records:

* a hash of the parameters that produced it (extraction window, model, max length, ...),
* the git commit of the code that produced it,
* the sha256 of each file.

:func:`check` refuses to hand back a cache whose parameters no longer match, instead of
returning plausible-looking garbage.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

MANIFEST = Path("data/cache/MANIFEST.json")


class StaleCache(RuntimeError):
    """The cache on disk was built with different parameters than the caller asked for."""


def params_hash(params: dict) -> str:
    """Stable hash of a parameter dict, so key order cannot change the fingerprint."""
    blob = json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def file_digest(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_commit(default: str = "unknown") -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=20, check=False,
        )
        return out.stdout.strip() or default
    except Exception:  # noqa: BLE001 - never let bookkeeping break a build
        return default


def load(path: Path | str = MANIFEST) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def record(
    key: str,
    files: dict[str, Path | str],
    params: dict,
    note: str = "",
    path: Path | str = MANIFEST,
) -> dict:
    """Write (or replace) one manifest entry describing the files just produced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = load(path)
    entry = {
        "params_hash": params_hash(params),
        "params": params,
        "git_commit": git_commit(),
        "created": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": note,
        "files": {
            name: {"sha256": file_digest(f), "bytes": Path(f).stat().st_size}
            for name, f in files.items()
            if Path(f).exists()
        },
    }
    doc[key] = entry
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry


def check(key: str, params: dict, path: Path | str = MANIFEST) -> dict:
    """Return the manifest entry, or raise :class:`StaleCache` if parameters moved."""
    doc = load(path)
    if key not in doc:
        raise StaleCache(f"no cache entry {key!r} in {path}; build it first")
    entry = doc[key]
    want = params_hash(params)
    if entry.get("params_hash") != want:
        raise StaleCache(
            f"cache {key!r} was built with different parameters.\n"
            f"  on disk : {entry.get('params', {})}\n"
            f"  wanted  : {params}\n"
            "Rebuild the cache (the extraction or the model changed) rather than using it."
        )
    return entry


def is_fresh(key: str, params: dict, path: Path | str = MANIFEST) -> bool:
    try:
        check(key, params, path)
        return True
    except StaleCache:
        return False
