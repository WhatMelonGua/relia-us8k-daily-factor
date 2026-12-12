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


def momentum_layer(wide: pd.DataFrame, lookback: int, skip: int = 0) -> pd.DataFrame:
    """Total return from ``lookback`` sessions ago to ``skip`` sessions ago.

    ``skip=21`` is 12-1 momentum: the most recent month is dropped.  It beat ``skip=0`` in
    both training years and the skip sweep is a smooth peak at 21, not a spike (trial 0014).
    """
    if skip >= lookback:
        raise ValueError(f"skip={skip} must be smaller than lookback={lookback}")
    value = wide.shift(skip) / wide.shift(lookback) - 1.0
    long = value.stack().rename("value").reset_index()
    long.columns = ["date", "ticker", "value"]
    return long.dropna(subset=["value"]).reset_index(drop=True)


def turnover_layer(volume: pd.DataFrame, short: int = 21, long: int = 252) -> pd.DataFrame:
    """Negative relative turnover: quiet names score high (Lee & Swaminathan 2000).

    Momentum continues among low-turnover winners and reverses among high-turnover ones, so
    dividing by recent activity is a conditioner rather than a standalone signal -- on its own
    it scores only 0.0094 / 0.0050, but as ``mom + 0.15 * (-turnover)`` it lifts both training
    years (trial 0026).  Negated so that "low turnover" is the positive direction.
    """
    ratio = (volume.rolling(short, min_periods=max(1, short - 6)).mean() /
             volume.rolling(long, min_periods=max(1, long - 52)).mean())
    value = -ratio
    long_frame = value.stack().rename("value").reset_index()
    long_frame.columns = ["date", "ticker", "value"]
    return long_frame.dropna(subset=["value"]).reset_index(drop=True)


def news_overlay_layer(period: str, universe: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-filing news score, zero-filled across the universe and centred there.

    The centring has to happen on the full cross-section, not on the ~25 names that filed:
    ``z`` over 25 rows and ``z`` over 494 rows (473 of them zero) put a completely different
    meaning on the layer's weight.  All the lambda sweeps in trials 0010-0014 used the
    full-grid version, so the production path must match it exactly.
    """
    from src.model import news  # noqa: PLC0415 - keeps torch out of the import graph

    scores = news.load(period)[["date", "ticker", "value"]]
    if universe is None:
        return scores
    frame = universe[["date", "ticker"]].drop_duplicates().merge(
        scores, on=["date", "ticker"], how="left")
    frame["value"] = frame["value"].fillna(0.0)
    grouped = frame.groupby("date")["value"]
    frame["value"] = ((frame["value"] - grouped.transform("mean")) /
                      grouped.transform("std").replace(0, 1))
    return frame.dropna(subset=["value"])


def compose(
    layers: Mapping[str, pd.DataFrame],
    weights: Mapping[str, float],
    pre_scored: set[str] | None = None,
) -> pd.DataFrame:
    """Weighted sum of z-scored layers on the (date, ticker) grid.

    A name missing from a layer simply does not contribute that layer -- so a sparse
    event layer tilts the names it knows about without dropping everybody else.

    Layers listed in ``pre_scored`` are already centred on the full cross-section (they need
    the universe to do it), so they are not centred again.
    """
    pre_scored = pre_scored or set()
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
        part = frame if name in pre_scored else zscore_by_day(frame)
        part = part.assign(value=part["value"] * weight).rename(columns={"value": name})
        total = part if total is None else total.merge(part, on=["date", "ticker"], how="outer")

    if total is None:
        raise ValueError("every layer had weight 0")

    cols = [c for c in total.columns if c not in ("date", "ticker")]
    total["value"] = total[cols].fillna(0.0).sum(axis=1)
    return total[["date", "ticker", "value"]].dropna().reset_index(drop=True)


def build(wide: pd.DataFrame, cfg: Mapping, period: str = "train",
          universe: pd.DataFrame | None = None,
          volume: pd.DataFrame | None = None) -> pd.DataFrame:
    """Materialise every layer named in a config and compose them."""
    layers: dict[str, pd.DataFrame] = {}
    weights: dict[str, float] = {}
    pre_scored: set[str] = set()
    if universe is None:
        universe = wide.stack().rename("v").reset_index()[["date", "ticker"]]

    for name, spec in (cfg.get("layers") or {}).items():
        kind = spec.get("kind")
        if kind == "momentum":
            layers[name] = momentum_layer(wide, int(spec["lookback"]), int(spec.get("skip", 0)))
        elif kind == "turnover":
            if volume is None:
                raise ValueError(
                    f"layer {name!r} needs volume; pass volume= to build() (build_factor.py does)")
            layers[name] = turnover_layer(volume, int(spec.get("short", 21)),
                                          int(spec.get("long", 252)))
        elif kind == "heterogeneous":
            from src.model import ensemble  # noqa: PLC0415 - keeps lightgbm out of the graph

            ensemble.build(period)
            layers[name] = ensemble.load(period)[["date", "ticker", "value"]]
        elif kind == "news_overlay":
            layers[name] = news_overlay_layer(period, universe)
            pre_scored.add(name)
        else:
            raise NotImplementedError(
                f"layer {name!r} has kind {kind!r}.  Available: 'momentum', 'turnover', "
                "'news_overlay'.  Add the branch here when a trials/ result is promoted (ADR-005)."
            )
        weights[name] = float(spec.get("weight", 1.0))
    return compose(layers, weights, pre_scored=pre_scored)


def finalise(factor: pd.DataFrame) -> pd.DataFrame:
    """Last pass before writing: no NaN, no duplicates, sorted, rounded."""
    out = factor.dropna(subset=["value"]).drop_duplicates(subset=["date", "ticker"])
    out = out.sort_values(["date", "ticker"]).reset_index(drop=True)
    out["value"] = out["value"].astype(float).round(8)
    return out
