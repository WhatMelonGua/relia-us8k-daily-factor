"""Generate ``trials/INDEX.md`` from the per-trial ``status.json`` files.

This table is the skeleton of the write-up: the rules explicitly ask what did *not*
work, so dropped trials are listed with the same weight as kept ones.

A trial directory holds::

    status.json   {id, slug, date, status, hypothesis, conclusion, metrics,
                   merged_into, decisions}
    trial.py      the throwaway implementation (kept after merging, as evidence)
    config.yaml   parameters
    metrics.json  raw numbers
    notes.md      free-form reasoning

``status`` is one of ``pending | kept | dropped | merged``.  ``merged`` must name the
module it became in ``merged_into`` (ADR-005).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

TRIALS = Path("trials")
OUT = TRIALS / "INDEX.md"

_ICON = {"merged": "并入", "kept": "留下", "dropped": "弃用", "pending": "进行中"}


def _load_status(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc


def collect(trials: Path = TRIALS) -> list[dict]:
    rows = []
    for status_file in sorted(trials.glob("*/status.json")):
        rec = _load_status(status_file)
        rec.setdefault("id", status_file.parent.name.split("_")[0])
        rec.setdefault("slug", status_file.parent.name)
        rec.setdefault("status", "pending")
        rec["dir"] = status_file.parent.name
        rows.append(rec)
    return rows


def write_index(trials: Path = TRIALS, out: Path = OUT) -> Path:
    rows = collect(trials)
    lines = [
        "# trials — 测试尝试总表（自动生成，勿手改）",
        "",
        "> 由 `python tasks.py trials-index` 从各 `status.json` 生成。",
        "> 并入标准见 `agent/INDEX.md`：四条全过才准搬进 `src/`。",
        "",
    ]
    if not rows:
        lines.append("_还没有记录。_")
    else:
        lines += [
            "| # | 尝试 | 状态 | 结论 | 变成 | ADR |",
            "|---|---|---|---|---|---|",
        ]
        for rec in rows:
            into = ", ".join(f"`{x}`" for x in rec.get("merged_into") or []) or "—"
            adr = ", ".join(rec.get("decisions") or []) or "—"
            conclusion = (rec.get("conclusion") or "").replace("|", "\\|")
            lines.append(
                f"| {rec['id']} | [`{rec['slug']}`](./{rec['dir']}) | "
                f"{_ICON.get(rec['status'], rec['status'])} | {conclusion} | {into} | {adr} |"
            )

    # headline metrics, when a trial recorded them
    with_metrics = [r for r in rows if r.get("metrics")]
    if with_metrics:
        lines += ["", "## 数字", ""]
        for rec in with_metrics:
            flat = ", ".join(f"{k}={v}" for k, v in rec["metrics"].items())
            lines.append(f"- **{rec['id']} {rec['slug']}**: {flat}")

    lines += [
        "",
        "---",
        f"_共 {len(rows)} 条；"
        f"{sum(r['status'] == 'merged' for r in rows)} 条已并入，"
        f"{sum(r['status'] == 'dropped' for r in rows)} 条弃用。_",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def record(trial_dir: Path | str, metrics: dict, merge: bool = False) -> Path:
    """Write ``metrics.json`` next to a trial and refresh the index."""
    trial_dir = Path(trial_dir)
    path = trial_dir / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if merge:
        write_index()
    return path


def summary_table(rows: list[dict]) -> str:
    return pd.DataFrame(rows).to_string(index=False) if rows else "(empty)"
