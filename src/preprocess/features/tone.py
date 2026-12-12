"""Tone features from 8-K text, via an encoder that cannot know the future.

Model choice and the honesty argument: ADR-003.  ``ProsusAI/finbert`` is BERT-base
(2018/19) fine-tuned on Financial PhraseBank (2014) and Reuters TRC2 (~2008-2014), so its
knowledge cannot contain anything about 2024-2026.  ``yiyanghkust/finbert-tone`` is the
same base model on 10-K/10-Q sentences.  Both must still be declared in the write-up.

What is computed per filing
---------------------------
1. a *signal window*: the headline, the lede, then sentences that mention numbers or
   guidance -- capped at ``max_chars`` (see :func:`signal_text`),
2. FinBERT's positive / negative / neutral probabilities for that window,
3. the mean-pooled last hidden state (768-d), for a frozen-embedding head later.

Why a window and not the document: the 8-K body is the same SEC cover page in 12,688 of
12,691 filings (trial 0003), and the pack truncates at 30,000 characters.  The first
~1,200 characters around the headline carry most of the tone information for a fraction
of the compute.

Cache
-----
data/cache/finbert/<split>/{index.parquet, sentiment.parquet, embeddings.npy}
guarded by data/cache/MANIFEST.json (params hash + git commit + sha256), see
``src/preprocess/cache.py`` and PITFALLS P-04.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import cache, filings

MODEL_NAME = "ProsusAI/finbert"
#: Pinned so the cache cannot silently change under us (declare this in the write-up).
MODEL_REVISION = "0bc2ac10dda6"
MODEL_DIR = Path("data/cache/models")
#: Files transformers needs; the repo also ships TF/Flax weights we skip.
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer_config.json",
               "vocab.txt", "special_tokens_map.json")
CACHE_DIR = Path("data/cache/finbert")
#: HuggingFace must cache inside the workspace: the file sandbox refuses %USERPROFILE%.
HF_HOME = Path("data/cache/hf")

#: Defaults that make up the cache fingerprint.  Change one -> the cache is stale.
DEFAULTS = {
    # bump when the cache *schema* changes, so a rebuild is forced
    "cache_version": 3,
    "model": MODEL_NAME,
    "model_revision": MODEL_REVISION,
    "max_length": 256,
    "lead_sentences": 3,
    "max_chars": 1200,
    "max_keyword_sentences": 10,
    "pooling": "mean",
}

_ITEM = re.compile(r"Item\s+\d+\.\d{2}", re.IGNORECASE)
_TAIL = ("Item 9.01", "SIGNATURES", "Signature")

#: Legal boilerplate that sits at the end of press releases.  Without this cut the
#: keyword filter drags safe-harbour paragraphs into the window (9.7% of filings before
#: the fix) and FinBERT ends up scoring the lawyer, not the quarter.
_BOILERPLATE = re.compile(
    r"(?i)(forward\s*-?\s*looking\s+statements?|safe\s*-?\s*harbor|"
    r"actual results (?:may|could|might) differ|"
    r"private securities litigation reform act|"
    r"does not undertake any obligation|"
    r"undue reliance on)"
)

#: Abbreviations that must not end a sentence.  Masked before splitting, restored after,
#: so "D.R. Horton" and "ST. PAUL, Minn. – Jan. 23" survive intact.
_ABBREVIATIONS = (
    "U.S.", "U.K.", "E.U.", "D.R.", "L.L.C.", "N.A.", "S.A.",
    "Inc.", "Corp.", "Co.", "Ltd.", "plc.", "Jr.", "Sr.", "Mr.", "Ms.", "Mrs.", "Dr.",
    "St.", "No.", "vs.", "e.g.", "i.e.", "approx.", "est.", "incl.", "dept.",
    "Jan.", "Feb.", "Mar.", "Apr.", "Jun.", "Jul.", "Aug.", "Sep.", "Sept.", "Oct.",
    "Nov.", "Dec.",
)
_MASK = "\x01"

_EXHIBIT_PREFIX = re.compile(
    r"^(?:(?:Document\s+)?(?:Exhibit|EXHIBIT)\s+9\d(?:\.\d+)?|EX-?9\d(?:\.\d+)?)\s*",
    re.IGNORECASE,
)

#: Below this many characters a cleaned document is treated as unusable (pure safe
#: harbour, or an empty exhibit) and the 8-K body is preferred instead.
MIN_USEFUL_CHARS = 80
_KEYWORDS = re.compile(
    r"(?i)\b(raise[sd]?|lower(?:s|ed)?|increas(?:e|es|ed)|decreas(?:e|es|ed)|"
    r"expect(?:s|ed)?|outlook|guidance|forecast|anticipat(?:e|es|ed)|"
    r"record|dividend|buyback|repurchas\w*|restructur\w*|impair\w*|"
    r"investigat\w*|lawsuit|litigation|recall\w*|cybersecurity|breach\w*|"
    r"layoff\w*|write-?down|writedown|revenue|earnings|per share|margin|"
    r"free cash flow|going concern|default\w*|bankrupt\w*|resign\w*|appoint\w*)\b"
    r"|\b\d+(?:\.\d+)?\s?(?:%|percent|billion|million|bps)\b"
    r"|[$€£]\s?\d"
)


# ----------------------------------------------------------------- text extraction
def strip_cover_page(text: str) -> str:
    """Drop the SEC cover page and the exhibits/signature tail from an 8-K body.

    The cover page is boilerplate in 12,688 of 12,691 filings; the item text starts at the
    first ``Item X.XX`` marker and ends at the last ``Item 9.01`` / signature block.
    """
    match = _ITEM.search(text)
    if not match:
        return text
    start = match.start()
    body = text[start:]
    cuts = [body.rfind(marker) for marker in _TAIL]
    cuts = [c for c in cuts if c > 0]
    if cuts:
        body = body[: min(cuts)]
    return body


def strip_exhibit_header(text: str) -> str:
    """Drop the ``Document Exhibit 99.1`` / ``EX-99`` prefixes in front of the headline.

    In the pack the header usually sits on the *same line* as the headline, sometimes
    twice (``EX-99 Exhibit 99 FOR IMMEDIATE RELEASE Net sales ...``), so this strips by
    pattern and repeats until nothing matches.
    """
    text = text.lstrip()
    while True:
        stripped = _EXHIBIT_PREFIX.sub("", text, count=1)
        if stripped == text:
            break
        text = stripped
    return text.lstrip()


def cut_boilerplate(text: str) -> str:
    """Remove the forward-looking-statements section, or reject a boilerplate-only document.

    Two outcomes, one rule -- how much real content precedes the first safe-harbour
    sentence?

    * at least :data:`MIN_USEFUL_CHARS` -> the section is a tail: drop it,
    * less than that -> the document *is* the disclaimer (CF Industries' slide backups,
      some 8-K bodies): return ``""`` so :func:`best_document` falls back to another
      document instead of handing FinBERT a page of lawyers.
    """
    match = _BOILERPLATE.search(text)
    if not match:
        return text
    head = text[: match.start()]
    if len(head.strip()) < MIN_USEFUL_CHARS:
        return ""
    return head


def _clean_exhibit(text: str) -> str:
    return cut_boilerplate(strip_exhibit_header(text))


def _clean_body(text: str) -> str:
    return cut_boilerplate(strip_cover_page(text))


def best_document(rec: dict) -> tuple[str, str]:
    """The most informative document of a filing: preferred exhibit, else the 8-K body.

    Some exhibits are nothing but a safe-harbour page (CF Industries' slide backups), so
    when the cleaned exhibit is too thin we prefer the 8-K body's item text.
    """
    docs = rec.get("documents") or []
    exhibits = [d for d in docs if (d.get("type") or "").upper().startswith("EX-")]
    body = next((d for d in docs if (d.get("type") or "") in ("8-K", "8-K/A")), None)
    body_text = _clean_body(body.get("text") or "") if body else ""

    if exhibits:
        def rank(doc: dict) -> tuple[int, str]:
            name = (doc.get("type") or "").upper()
            exact = name in ("EX-99.1", "EX-99.01", "EX-99")
            return (0 if exact else 1, name)

        chosen = sorted(exhibits, key=rank)[0]
        exhibit_text = _clean_exhibit(chosen.get("text") or "")
        if len(exhibit_text) >= MIN_USEFUL_CHARS or len(body_text) <= len(exhibit_text):
            return "exhibit", exhibit_text
        return "body", body_text

    if body is None:
        return "none", ""
    return "body", body_text


def sentences(text: str) -> list[str]:
    """Cheap sentence split that breaks on bullets and keeps abbreviations intact.

    "D.R. Horton ... in the U.S. ... Jan. 23" must not become four fragments, otherwise
    the window is mostly debris by the time it reaches the tokenizer.
    """
    text = re.sub(r"[•·]", " . ", text)
    for index, abbreviation in enumerate(_ABBREVIATIONS):
        text = text.replace(abbreviation, f"{_MASK}{index}{_MASK}")
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    restore = re.compile(f"{_MASK}(\\d+){_MASK}")
    out = []
    for part in parts:
        part = restore.sub(lambda m: _ABBREVIATIONS[int(m.group(1))], part).strip()
        if part:
            out.append(part)
    return out


def signal_text(
    rec: dict,
    lead_sentences: int = DEFAULTS["lead_sentences"],
    max_chars: int = DEFAULTS["max_chars"],
    max_keyword_sentences: int = DEFAULTS["max_keyword_sentences"],
) -> tuple[str, str]:
    """The window we encode: headline + lede + number/guidance sentences."""
    kind, raw = best_document(rec)
    if not raw:
        return "", kind
    sents = sentences(raw)
    picked = sents[:lead_sentences]
    budget = max_chars
    if len(" ".join(picked)) < budget:
        for sentence in sents[lead_sentences:]:
            if len(picked) >= lead_sentences + max_keyword_sentences:
                break
            if _KEYWORDS.search(sentence):
                picked.append(sentence)
                if len(" ".join(picked)) >= budget:
                    break
    return " ".join(picked)[:max_chars], kind


# ------------------------------------------------------------------------ encoding
def ensure_model_files(name: str = MODEL_NAME, revision: str = MODEL_REVISION,
                       target: Path | None = None) -> Path:
    """Download the model files into ``data/cache/models`` and return that directory.

    Why not ``from_pretrained("ProsusAI/finbert")``: huggingface_hub lays its cache out
    with symlinks, and creating symlinks needs a privilege this machine does not grant
    (WinError 1314).  Fetching the five files we need by plain HTTPS keeps the loader
    offline, deterministic, and hashable -- which is also what the declaration in the
    write-up wants.
    """
    import urllib.request  # noqa: PLC0415

    folder = Path(target or MODEL_DIR / name.split("/")[-1])
    folder.mkdir(parents=True, exist_ok=True)
    for filename in MODEL_FILES:
        dest = folder / filename
        if dest.exists() and dest.stat().st_size > 100:
            continue
        last = None
        for ref in (revision, "main"):
            url = f"https://huggingface.co/{name}/resolve/{ref}/{filename}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "relia-us8k"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    blob = resp.read()
                dest.write_bytes(blob)
                print(f"  fetched {filename} ({len(blob) / 1e6:.1f} MB) [{ref}]", flush=True)
                last = None
                break
            except Exception as exc:  # noqa: BLE001
                last = f"{type(exc).__name__}: {str(exc)[:80]}"
        if last:
            raise RuntimeError(f"could not fetch {filename} from {name}: {last}")
    return folder


def load_model(name: str = MODEL_NAME, device: str | None = None,
               revision: str = MODEL_REVISION):
    """Load FinBERT from the local copy.  Imports torch lazily."""
    os.environ.setdefault("HF_HOME", str(HF_HOME.resolve()))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch  # noqa: PLC0415 - deliberately lazy
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = ensure_model_files(name, revision)
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(folder), local_files_only=True
    ).to(device).eval()
    return model, tokenizer, device


def _label_positions(model) -> dict[str, int]:
    out = {}
    for index, label in model.config.id2label.items():
        out[str(label).lower()] = int(index)
    for need in ("positive", "negative", "neutral"):
        if need not in out:
            raise ValueError(f"{MODEL_NAME} has no {need!r} label: {model.config.id2label}")
    return out


def encode(texts: list[str], model, tokenizer, device: str,
           batch_size: int = 16, max_length: int = DEFAULTS["max_length"],
           fp16: bool | None = None, progress_every: int = 2000):
    """Return ``(probabilities[N, 3], embeddings[N, hidden])`` in pos/neg/neutral order."""
    import torch  # noqa: PLC0415

    if fp16 is None:
        fp16 = device == "cuda"
    labels = _label_positions(model)
    order = [labels["positive"], labels["negative"], labels["neutral"]]
    n = len(texts)
    probs = np.zeros((n, 3), dtype=np.float32)
    hidden_size = model.config.hidden_size
    embeddings = np.zeros((n, hidden_size), dtype=np.float32)

    for start in range(0, n, batch_size):
        chunk = texts[start:start + batch_size]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_length,
                        return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model(**enc, output_hidden_states=True)
            logits = out.logits.float()
            probability = torch.softmax(logits, dim=-1)[:, order].float().cpu().numpy()
            last = out.hidden_states[-1].float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (last * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        probs[start:start + len(chunk)] = probability
        embeddings[start:start + len(chunk)] = pooled.cpu().numpy()
        if progress_every and (start // batch_size) % max(1, progress_every // batch_size) == 0:
            print(f"  encoded {start + len(chunk)}/{n}", flush=True)

    return probs, embeddings


# --------------------------------------------------------------------------- build
def cache_params(extra: dict | None = None) -> dict:
    params = dict(DEFAULTS)
    if extra:
        params.update(extra)
    return params


def cache_key(split: str) -> str:
    return f"finbert_{split}"


def paths(split: str) -> dict[str, Path]:
    base = CACHE_DIR / split
    return {
        "index": base / "index.parquet",
        "sentiment": base / "sentiment.parquet",
        "embeddings": base / "embeddings.npy",
    }


def build(split: str, limit: int | None = None, batch_size: int = 16,
          device: str | None = None, fp16: bool | None = None,
          overwrite: bool = False) -> dict:
    """Extract windows, encode them, and write the three cache files + manifest entry."""
    params = cache_params({"split": split, "pack": f"filings_{split}.jsonl.gz"})
    out = paths(split)
    if not overwrite and cache.is_fresh(cache_key(split), params) and out["index"].exists():
        entry = cache.check(cache_key(split), params)
        print(f"{cache_key(split)} is fresh ({entry['created']}, {entry['git_commit']})")
        return entry

    texts, meta = [], []
    for i, rec in enumerate(filings.iter_records(split)):
        if limit is not None and i >= limit:
            break
        text, kind = signal_text(rec)
        texts.append(text or " ")
        meta.append(
            {
                "accession": rec["accession"],
                "ticker": rec["ticker"],
                "sector": rec["sector"],
                "accepted": pd.Timestamp(rec["accepted"]),
                "form": rec["form"],
                "items": (rec.get("items") or "").strip(),
                "kind": kind,
                "text_len": len(text),
                # keeps the window inspectable without re-parsing the pack
                "preview": text[:200],
            }
        )
    print(f"{split}: {len(texts)} filings, mean window {np.mean([m['text_len'] for m in meta]):.0f} chars")

    model, tokenizer, resolved = load_model(device=device)
    print(f"model {MODEL_NAME} on {resolved} (fp16={fp16 if fp16 is not None else resolved == 'cuda'})")
    probs, embeddings = encode(texts, model, tokenizer, resolved, batch_size=batch_size,
                               max_length=params["max_length"], fp16=fp16)

    base = CACHE_DIR / split
    base.mkdir(parents=True, exist_ok=True)
    index = pd.DataFrame(meta)
    index.to_parquet(out["index"], index=False)
    sentiment = pd.DataFrame(
        {
            "accession": index["accession"],
            "p_pos": probs[:, 0],
            "p_neg": probs[:, 1],
            "p_neu": probs[:, 2],
        }
    )
    sentiment.to_parquet(out["sentiment"], index=False)
    np.save(out["embeddings"], embeddings)

    entry = cache.record(
        cache_key(split),
        files=out,
        params=params,
        note=f"{len(texts)} filings encoded with {MODEL_NAME}",
    )
    print(f"wrote {base} ({len(texts)} rows, {embeddings.shape[1]}-d) "
          f"params_hash={entry['params_hash']}")
    return entry


def load(split: str, params: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Read a cache, refusing a stale one."""
    params = params or cache_params({"split": split, "pack": f"filings_{split}.jsonl.gz"})
    cache.check(cache_key(split), params)
    out = paths(split)
    return (
        pd.read_parquet(out["index"]),
        pd.read_parquet(out["sentiment"]),
        np.load(out["embeddings"]),
    )
