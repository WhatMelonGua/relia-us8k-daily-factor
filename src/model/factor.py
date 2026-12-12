"""Compose the factor from layers (ADR-001).

A layer is a long frame ``date, ticker, value``; :func:`compose` z-scores each layer
across the cross-section of each day, scales it by its weight and adds them up.  That is
all the machinery needed, and it keeps every experiment comparable: a new signal is a
new layer, not a new pipeline.

The three layers the design calls for::

    A  slow news state   (40-90 day lookback, decayed)  -- dense, owns the pass mark
    B  recent event       (2-10 day lookback)           -- sparse, owns the upside
    C  dense base         (momentum/vol/reversal)       -- keeps the tails from tying

Only C exists today (stage 0).  It exists to make the rebuild command real and to give
every later layer something to beat.
"""
from __future__ import annotations

from typing import Mapping

import pandas as pd


def zscore_by_day(df: pd.DataFrame, col: str = "value") -> pd.DataFrame:
    """Cross-sectional z-score of each day.  Needed so layers with different units add up."""
    out = df.copy()
    g = out.groupby("date")[col]
    mean = g.transform("mean")
    sd = g.transform("std").replace(0.0, pd.NA)
    out[col] = ((out[col] - mean) / sd).astype(float)
    return out.dropna(subset=[col])


def momentum_layer(wide: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Total return over the last ``lookback`` sessions, stamped on the decision date."""
    past = wide.shift(lookback)
    value = wide / past - 1.0
    long = value.stack().rename("value").reset_index()
    long.columns = ["date", "ticker", "value"]
    return long.dropna(subset=["value"]).reset_index(drop=True)


def compose(
    layers: Mapping[str, pd.DataFrame],
    weights: Mapping[str, float],
) -> pd.DataFrame:
    """Weighted sum of z-scored layers on the (date, ticker) grid.

    A name missing from a layer simply does not contribute that layer -- so a sparse
    event layer tilts the names it knows about without dropping everybody else.
    """
    if not layers:
        raise ValueError("compose() needs at least one layer")
    unknown = set(weights) - set(layers)
    if unknown:
        raise KeyError(f"weights given for missing layers: {sorted(unknown)}")

    total: pd.DataFrame | None = None
    for name, frame in layers.items():
        weight = float(weights.get(name, 1.0))
        if weight == 0.0:
            continue
        part = zscore_by_day(frame)
        part = part.assign(value=part["value"] * weight).rename(columns={"value": name})
        total = part if total is None else total.merge(part, on=["date", "ticker"], how="outer")

    if total is None:
        raise ValueError("every layer had weight 0")

    cols = [c for c in total.columns if c not in ("date", "ticker")]
    total["value"] = total[cols].fillna(0.0).sum(axis=1)
    return total[["date", "ticker", "value"]].dropna().reset_index(drop=True)


def build(wide: pd.DataFrame, cfg: Mapping) -> pd.DataFrame:
    """Materialise every layer named in a config and compose them."""
    layers: dict[str, pd.DataFrame] = {}
    weights: dict[str, float] = {}
    for name, spec in (cfg.get("layers") or {}).items():
        kind = spec.get("kind")
        if kind == "momentum":
            layers[name] = momentum_layer(wide, int(spec["lookback"]))
        else:
            raise NotImplementedError(
                f"layer {name!r} has kind {kind!r}.  Available today: 'momentum'. "
                "Add the branch here when a trials/ result is promoted (ADR-005)."
            )
        weights[name] = float(spec.get("weight", 1.0))
    return compose(layers, weights)


def finalise(factor: pd.DataFrame) -> pd.DataFrame:
    """Last pass before writing: no NaN, no duplicates, sorted, rounded."""
    out = factor.dropna(subset=["value"]).drop_duplicates(subset=["date", "ticker"])
    out = out.sort_values(["date", "ticker"]).reset_index(drop=True)
    out["value"] = out["value"].astype(float).round(8)
    return out
