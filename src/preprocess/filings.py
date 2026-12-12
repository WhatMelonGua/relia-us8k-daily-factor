"""Read the 8-K pack.

One JSON object per line, gzipped.  The text is the heavy part: ~378M characters across
both splits, so nothing here loads everything eagerly.  Pick the accessor you need:

    metadata(split)      small DataFrame, no document text -- cheap, use for profiling
    iter_records(split)  streaming generator of raw dicts -- use for text work
    documents(split)     one row per document, text truncated -- only when you must

Facts this module encodes (see agent/FACTS.md)
---------------------------------------------
* 8-K bodies are 12,688/12,691 the same SEC cover boilerplate; the news is in the EX-99
  exhibit.  :func:`primary_text` picks the exhibit when there is one.
* Documents are already cut at 30,000 characters by the pack itself.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator

import pandas as pd

PACK = Path("raw")
SPLITS = ("train", "test")


def companies(root: Path | str = PACK) -> pd.DataFrame:
    """``ticker, sector`` for the 499 companies in the universe.

    ``root`` may be the pack directory or the CSV itself.
    """
    path = Path(root)
    if path.is_dir():
        path = path / "companies.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; it ships with the data pack")
    df = pd.read_csv(path)
    return df.sort_values("ticker").reset_index(drop=True)


def pack_path(split: str, root: Path | str = PACK) -> Path:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = Path(root) / f"filings_{split}.jsonl.gz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found.  The pack is public; fetch it into raw/ with:\n"
            "  huggingface-cli download relia-ai/us-8k-filings --repo-type dataset --local-dir raw"
        )
    return path


def iter_records(split: str, root: Path | str = PACK) -> Iterator[dict]:
    """Stream raw filing dicts (including all document text).  Memory-safe."""
    with gzip.open(pack_path(split, root), "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def metadata(split: str, root: Path | str = PACK) -> pd.DataFrame:
    """Filing-level table without document text."""
    rows = []
    for rec in iter_records(split, root):
        docs = rec.get("documents") or []
        rows.append(
            {
                "ticker": rec["ticker"],
                "company": rec["company"],
                "sector": rec["sector"],
                "accession": rec["accession"],
                "form": rec["form"],
                "accepted": pd.Timestamp(rec["accepted"]),
                "items": (rec.get("items") or "").strip(),
                "url": rec.get("url"),
                "n_docs": len(docs),
                "doc_types": ",".join(d.get("type", "") for d in docs),
                "chars": sum(len(d.get("text") or "") for d in docs),
            }
        )
    df = pd.DataFrame(rows)
    df["accepted"] = pd.to_datetime(df["accepted"], utc=True)
    return df.sort_values(["ticker", "accepted"]).reset_index(drop=True)


def documents(split: str, max_chars: int | None = None, root: Path | str = PACK) -> pd.DataFrame:
    """Document-level table.  ``max_chars`` truncates the text before it hits memory."""
    rows = []
    for rec in iter_records(split, root):
        for doc in rec.get("documents") or []:
            text = doc.get("text") or ""
            if max_chars is not None:
                text = text[:max_chars]
            rows.append(
                {
                    "ticker": rec["ticker"],
                    "accession": rec["accession"],
                    "accepted": pd.Timestamp(rec["accepted"]),
                    "form": rec["form"],
                    "items": (rec.get("items") or "").strip(),
                    "doc_type": doc.get("type", ""),
                    "text": text,
                }
            )
    df = pd.DataFrame(rows)
    df["accepted"] = pd.to_datetime(df["accepted"], utc=True)
    return df


def is_exhibit(doc_type: str) -> bool:
    return doc_type.upper().startswith("EX-")


def primary_text(rec: dict, max_chars: int = 4000) -> str:
    """The informative text of one filing: the first exhibit, else the 8-K body.

    Why not the whole thing: the 8-K body is boilerplate, and the pack truncates at
    30,000 characters anyway -- the headline, the bullets and the CEO quote in the first
    few thousand characters carry most of the signal.  See agent/FACTS.md.
    """
    docs = rec.get("documents") or []
    exhibits = [d for d in docs if is_exhibit(d.get("type", ""))]
    chosen = exhibits[0] if exhibits else next(iter(docs), None)
    if chosen is None:
        return ""
    text = (chosen.get("text") or "").strip()
    # Drop the repeated "Document Exhibit 99.1" header the extraction leaves behind.
    if text[:10].lower().startswith("document e"):
        nl = text.find("\n")
        if 0 < nl < 60:
            text = text[nl + 1 :].strip()
    return " ".join(text.split())[:max_chars]


def item_list(items: str) -> list[str]:
    """``"2.02, 9.01"`` -> ``["2.02", "9.01"]``."""
    return [p.strip() for p in (items or "").replace(" ", "").split(",") if p.strip()]
