"""Trial 0025 -- pairwise ranking: change the output, not the data.

The competition scores a *rank correlation*.  Every model in this project has instead been
trained to predict a return number, then ranked afterwards -- a proxy objective.  Changing the
output changes both the loss and the amount of supervision available from the same two years:

    pointwise   per day, 499 labelled rows            loss = MSE on returns
    pairwise    per day, up to 499*498/2 = 124k pairs  loss = logistic on "did A beat B"

Same features, same universe, same years -- only the formulation differs.  Pairs are not
independent (ordering is transitive), so the effective gain is far below 124k, but the
objective now matches the metric instead of approximating it.

A/B, both fitted on 2024 and judged on 2025:
    linear scorer, MSE loss          (pointwise baseline)
    linear scorer, pairwise logistic (RankNet)

    python trials/0025_pairwise/run.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src.preprocess import filings, prices  # noqa: E402

END = pd.Timestamp("2025-12-31")
PAIRS_PER_DAY = 4000
EPOCHS = 60
LR = 5e-2
SEED = 0


def build():
    panel = prices.panel()
    close = panel.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    volume = panel.pivot(index="date", columns="ticker", values="volume").sort_index()
    close = close.reindex(volume.index).loc[:END]
    volume = volume.loc[:END]
    daily = close.pct_change()

    feats = {
        "r1": daily, "r5": close / close.shift(5) - 1.0,
        "r21": close / close.shift(21) - 1.0, "r63": close / close.shift(63) - 1.0,
        "r126": close / close.shift(126) - 1.0, "r252": close / close.shift(252) - 1.0,
        "vol21": daily.rolling(21, min_periods=15).std(),
        "vol252": daily.rolling(252, min_periods=200).std(),
        "dist_high": close / close.rolling(252, min_periods=200).max() - 1.0,
        "vol_ratio": (volume.rolling(5, min_periods=4).mean() /
                      volume.rolling(63, min_periods=40).mean()),
        "mom12_1": close.shift(21) / close.shift(252) - 1.0,
    }
    names = list(feats)
    dates = close.index
    stacked = []
    for name in names:
        wide = feats[name]
        mean = wide.mean(axis=1).values[:, None]
        std = wide.std(axis=1).values[:, None]
        stacked.append(((wide - mean) / (std + 1e-9)).to_numpy(dtype=np.float32))
    x = np.clip(np.nan_to_num(np.stack(stacked, axis=-1)), -5, 5)

    rets = close.shift(-1) / close - 1.0
    sectors = filings.companies().set_index("ticker")["sector"]
    long = rets.stack().rename("ret").reset_index()
    long.columns = ["date", "ticker", "ret"]
    long["sector"] = long["ticker"].map(sectors)
    long["excess"] = long["ret"] - long.groupby(["date", "sector"])["ret"].transform("mean")
    y = (long.pivot(index="date", columns="ticker", values="excess")
         .reindex(index=dates, columns=list(close.columns)))
    mask = y.notna().to_numpy()
    y = np.nan_to_num(y.to_numpy(dtype=np.float32))
    return x, y, mask, dates, names


def rank_ic_of(model, x, y, mask, indices):
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x[indices])).squeeze(-1).numpy()
    ics = []
    for t in range(pred.shape[0]):
        valid = mask[indices][t]
        if valid.sum() < 100:
            continue
        a, b = pred[t][valid], y[indices][t][valid]
        if np.std(a) == 0 or np.std(b) == 0:
            continue
        ar = pd.Series(a).rank().to_numpy(); br = pd.Series(b).rank().to_numpy()
        ar -= ar.mean(); br -= br.mean()
        denominator = np.sqrt((ar * ar).sum() * (br * br).sum())
        if denominator:
            ics.append(float((ar * br).sum() / denominator))
    ics = np.asarray(ics)
    std = ics.std(ddof=1) if len(ics) > 1 else 0.0
    return {"ic": round(float(ics.mean()), 5),
            "t": round(float(ics.mean() / (std / np.sqrt(len(ics)))), 2) if std else None,
            "days": int(len(ics))}


def main() -> int:
    x, y, mask, dates, names = build()
    year = dates.year
    train_idx = np.where(year == 2024)[0]
    test_idx = np.where(year == 2025)[0]
    print(f"days: train {len(train_idx)}, test {len(test_idx)}, features {len(names)}")

    rng = np.random.default_rng(SEED)
    # ---- pairwise data: sample pairs per day, label +1 when i beats j
    left, right, labels = [], [], []
    for t in train_idx:
        valid = np.where(mask[t])[0]
        if len(valid) < 100:
            continue
        picks = rng.integers(0, len(valid), size=(PAIRS_PER_DAY, 2))
        i, j = valid[picks[:, 0]], valid[picks[:, 1]]
        keep = i != j
        i, j = i[keep], j[keep]
        diff = y[t][i] - y[t][j]
        sign = np.sign(diff)
        usable = sign != 0
        left.append((t, i[usable])); right.append((t, j[usable])); labels.append(sign[usable])
    print(f"pairwise samples: {sum(len(v) for v in labels):,}")

    # flatten properly
    times, idx_i, idx_j, lab = [], [], [], []
    for (t, i), (_, j), s in zip(left, right, labels):
        times.append(np.full(len(i), t)); idx_i.append(i); idx_j.append(j); lab.append(s)
    times = np.concatenate(times); idx_i = np.concatenate(idx_i)
    idx_j = np.concatenate(idx_j); lab = np.concatenate(lab).astype(np.float32)
    print(f"pairwise tensor: {len(times):,} pairs")

    # ---- model A: pointwise MSE
    torch.manual_seed(SEED)
    pointwise = nn.Linear(len(names), 1)
    optimiser = torch.optim.Adam(pointwise.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        pointwise.train()
        order = rng.permutation(len(train_idx))
        for start in range(0, len(order), 64):
            chunk = train_idx[order[start:start + 64]]
            xb = torch.from_numpy(x[chunk]); yb = torch.from_numpy(y[chunk])
            mb = torch.from_numpy(mask[chunk])
            optimiser.zero_grad()
            pred = pointwise(xb).squeeze(-1)
            loss = nn.functional.mse_loss(pred[mb], yb[mb] * 100.0)
            loss.backward(); optimiser.step()
    result_point = rank_ic_of(pointwise, x, y, mask, test_idx)
    print(f"  pointwise MSE      2025: {result_point}")

    # ---- model B: pairwise logistic (RankNet)
    torch.manual_seed(SEED)
    pairwise = nn.Linear(len(names), 1)
    optimiser = torch.optim.Adam(pairwise.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        pairwise.train()
        order = rng.permutation(len(times))
        for start in range(0, len(order), 8192):
            chunk = order[start:start + 8192]
            xi = torch.from_numpy(x[times[chunk], idx_i[chunk]])
            xj = torch.from_numpy(x[times[chunk], idx_j[chunk]])
            s = torch.from_numpy(lab[chunk])
            optimiser.zero_grad()
            diff = (pairwise(xi) - pairwise(xj)).squeeze(-1)
            loss = -nn.functional.logsigmoid(s * diff).mean()
            loss.backward(); optimiser.step()
    result_pair = rank_ic_of(pairwise, x, y, mask, test_idx)
    print(f"  pairwise logistic  2025: {result_pair}")

    # ---- model C: magnitude-weighted pairwise.  The plain version lost 44% because
    # "A beats B by 5%" and "by 0.01%" carry the same weight; scale each pair by |dy|.
    magnitude = np.abs(y[times, idx_i] - y[times, idx_j]).astype(np.float32)
    magnitude = magnitude / (magnitude.mean() + 1e-9)
    torch.manual_seed(SEED)
    weighted = nn.Linear(len(names), 1)
    optimiser = torch.optim.Adam(weighted.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        weighted.train()
        order = rng.permutation(len(times))
        for start in range(0, len(order), 8192):
            chunk = order[start:start + 8192]
            xi = torch.from_numpy(x[times[chunk], idx_i[chunk]])
            xj = torch.from_numpy(x[times[chunk], idx_j[chunk]])
            s = torch.from_numpy(lab[chunk])
            m = torch.from_numpy(magnitude[chunk])
            optimiser.zero_grad()
            diff = (weighted(xi) - weighted(xj)).squeeze(-1)
            loss = (-nn.functional.logsigmoid(s * diff) * m).mean()
            loss.backward(); optimiser.step()
    result_weighted = rank_ic_of(weighted, x, y, mask, test_idx)
    print(f"  pairwise x magnitude 2025: {result_weighted}")

    # ---- model D: multi-task, MSE keeps the magnitude, pairwise aligns the order
    torch.manual_seed(SEED)
    multi = nn.Linear(len(names), 1)
    optimiser = torch.optim.Adam(multi.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        multi.train()
        order = rng.permutation(len(times))
        for start in range(0, len(order), 4096):
            chunk = order[start:start + 4096]
            t_chunk = times[chunk]
            xi = torch.from_numpy(x[t_chunk, idx_i[chunk]])
            xj = torch.from_numpy(x[t_chunk, idx_j[chunk]])
            s = torch.from_numpy(lab[chunk])
            optimiser.zero_grad()
            diff = (multi(xi) - multi(xj)).squeeze(-1)
            rank_loss = -nn.functional.logsigmoid(s * diff).mean()
            # pull the same samples toward their own returns
            target_i = torch.from_numpy(y[t_chunk, idx_i[chunk]] * 100.0)
            point_loss = nn.functional.mse_loss(multi(xi).squeeze(-1), target_i)
            loss = point_loss + 0.3 * rank_loss
            loss.backward(); optimiser.step()
    result_multi = rank_ic_of(multi, x, y, mask, test_idx)
    print(f"  multi-task MSE+pair 2025: {result_multi}")

    print("\n  reference (same 2025 window): 12-1 momentum ~0.028")

    out = {"pointwise": result_point, "pairwise": result_pair,
           "pairwise_magnitude": result_weighted, "multitask": result_multi,
           "pairs": int(len(times)), "features": names}
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
