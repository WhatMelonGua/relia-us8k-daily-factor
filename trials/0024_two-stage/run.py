"""Trial 0024 -- two-stage: multi-horizon per-company price model, then a cross-sectional head.

Stage 1  per company, own price history only -> returns at h = 1..7 (a week).  This is a
         price predictor; it never sees a rank.
Stage 2  per company, [stage-1 output, its standing within the day's cross-section, own
         momentum] -> a value that is then ranked across the 499 names.

The only thing stage 2 can add is *conditional* re-ranking: the same signal strength maps to a
different rank depending on what the rest of the cross-section looks like that day (state of
dispersion, where this name sits among its peers).  If that carries no information, the
ranking is a monotone transform of stage 1 and nothing changes.

Two training regimes, as asked:
    frozen  stage 1 fitted alone, then frozen while stage 2 fits
    joint   both stages fitted end to end

Honest split so no number is in-sample (P-26): fit on 2024 H1, report 2024 H2 and 2025 --
both strictly out of time.  Momentum is recomputed on the same windows for comparison.

    python trials/0024_two-stage/run.py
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

from src.preprocess import prices  # noqa: E402

HORIZONS = (1, 2, 3, 4, 5, 6, 7)
HIDDEN = 12
DROPOUT = 0.2
EPOCHS = 300
LR = 3e-3
END = pd.Timestamp("2025-12-31")
WINDOWS = {"2024H2": ("2024-07-01", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}


def build():
    panel = prices.panel()
    close = panel.pivot(index="date", columns="ticker", values="adjclose").sort_index()
    volume = panel.pivot(index="date", columns="ticker", values="volume").sort_index()
    close = close.reindex(volume.index).loc[:END]
    volume = volume.loc[:END]
    daily = close.pct_change()

    feats = {
        "r1": daily,
        "r5": close / close.shift(5) - 1.0,
        "r21": close / close.shift(21) - 1.0,
        "r63": close / close.shift(63) - 1.0,
        "r126": close / close.shift(126) - 1.0,
        "r252": close / close.shift(252) - 1.0,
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
    x = np.nan_to_num(np.stack(stacked, axis=-1))
    x = np.clip(x, -5, 5)

    targets = {}
    for h in HORIZONS:
        targets[h] = np.nan_to_num((close.shift(-h) / close - 1.0).to_numpy(dtype=np.float32))
    mask = close.notna().to_numpy() & ~np.isnan(close.shift(-1).to_numpy(dtype=np.float32))
    return x, targets, mask, dates, list(close.columns), names


class TwoStage(nn.Module):
    def __init__(self, n_features: int, n_horizons: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.stage1 = nn.Linear(HIDDEN, n_horizons)      # h = 1..7, in price-return units
        self.stage2 = nn.Sequential(
            nn.Linear(n_horizons + 4, HIDDEN), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, 1))

    def forward(self, x, mask):
        encoded = self.encoder(x)
        s1 = self.stage1(encoded)                               # [B, N, 7]
        valid = mask.float()                                    # [B, N]
        p1 = s1[..., 0]                                         # [B, N] the h=1 forecast
        count = valid.sum(dim=1, keepdim=True).clamp(min=1.0)    # [B, 1]
        mean = (p1 * valid).sum(dim=1, keepdim=True) / count     # [B, 1]
        centred = (p1 - mean) * valid
        spread = ((centred ** 2).sum(dim=1, keepdim=True) / count).sqrt()  # [B, 1]
        z = centred / (spread + 1e-6)                            # [B, N]
        order = torch.argsort(torch.argsort(p1 * valid, dim=1, stable=True), dim=1, stable=True)
        rank = order.float() / count.clamp(min=2.0)              # [B, N] in [0, 1]
        width = p1.shape[1]
        context = torch.stack([rank, z,
                               spread.expand(-1, width), mean.expand(-1, width)], dim=-1)
        out = self.stage2(torch.cat([s1, context], dim=-1)).squeeze(-1)
        return out, s1


def rank_ic(pred, target, mask):
    ics = []
    for t in range(pred.shape[0]):
        valid = mask[t]
        if valid.sum() < 100:
            continue
        a, b = pred[t][valid], target[t][valid]
        if np.std(a) == 0 or np.std(b) == 0:
            continue
        ar = pd.Series(a).rank().to_numpy(); br = pd.Series(b).rank().to_numpy()
        ar -= ar.mean(); br -= br.mean()
        denominator = np.sqrt((ar * ar).sum() * (br * br).sum())
        if denominator:
            ics.append(float((ar * br).sum() / denominator))
    ics = np.asarray(ics)
    if not len(ics):
        return {"ic": None, "t": None, "days": 0}
    std = ics.std(ddof=1)
    return {"ic": round(float(ics.mean()), 5),
            "t": round(float(ics.mean() / (std / np.sqrt(len(ics)))), 2), "days": int(len(ics))}


def evaluate(model, x, targets, mask, dates, indices):
    model.eval()
    with torch.no_grad():
        out, _ = model(torch.from_numpy(x[indices]), torch.from_numpy(mask[indices]))
    pred = out.numpy()
    valid = mask[indices]
    for t in range(pred.shape[0]):
        if valid[t].sum() > 1:
            pred[t][valid[t]] -= pred[t][valid[t]].mean()
    return rank_ic(pred, targets[1][indices], valid)


def main() -> int:
    x, targets, mask, dates, tickers, names = build()
    year = dates.year
    month = dates.month
    train_idx = np.where((year == 2024) & (month <= 6))[0]
    windows = {label: np.where((dates >= pd.Timestamp(w[0])) & (dates <= pd.Timestamp(w[1])))[0]
               for label, w in WINDOWS.items()}
    print(f"days: train {len(train_idx)}, " +
          ", ".join(f"{k} {len(v)}" for k, v in windows.items()))

    x_in = torch.from_numpy(x[train_idx]); m_in = torch.from_numpy(mask[train_idx])
    y_in = {h: torch.from_numpy(targets[h][train_idx]) for h in HORIZONS}

    results = {}
    models = {}
    for regime in ("frozen", "joint"):
        torch.manual_seed(0)
        model = TwoStage(len(names), len(HORIZONS))
        optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
        if regime == "frozen":
            for epoch in range(EPOCHS // 2):
                model.train(); optimiser.zero_grad()
                encoded = model.encoder(x_in)
                s1 = model.stage1(encoded)
                loss = sum(nn.functional.mse_loss(
                    s1[..., i][m_in], y_in[h][m_in] * 100.0) for i, h in enumerate(HORIZONS))
                loss.backward(); optimiser.step()
            for param in model.encoder.parameters():
                param.requires_grad_(False)
            for param in model.stage1.parameters():
                param.requires_grad_(False)
        for epoch in range(EPOCHS):
            model.train(); optimiser.zero_grad()
            out, s1 = model(x_in, m_in)
            loss = nn.functional.mse_loss(out[m_in], y_in[1][m_in] * 100.0)
            if regime == "joint":
                loss = loss + 0.3 * sum(nn.functional.mse_loss(
                    s1[..., i][m_in], y_in[h][m_in] * 100.0)
                    for i, h in enumerate(HORIZONS))
            loss.backward(); optimiser.step()

        for label, indices in windows.items():
            results[f"{regime}_{label}"] = evaluate(model, x, targets, mask, dates, indices)
            print(f"  {regime:<7} {label}: {results[f'{regime}_{label}']}")
        models[regime] = model

    # momentum on the same windows
    mom = (x[..., names.index("mom12_1")])
    for label, indices in windows.items():
        results[f"momentum_{label}"] = rank_ic(mom[indices], targets[1][indices],
                                               mask[indices])
        print(f"  momentum {label}: {results[f'momentum_{label}']}")

    # ---- blend the two-stage output with momentum, same windows, same out-of-time scheme
    def centered(model_obj, indices):
        model_obj.eval()
        with torch.no_grad():
            out, _ = model_obj(torch.from_numpy(x[indices]), torch.from_numpy(mask[indices]))
        pred = out.numpy()
        valid = mask[indices]
        for t in range(pred.shape[0]):
            if valid[t].sum() > 1:
                pred[t][valid[t]] -= pred[t][valid[t]].mean()
        return pred, valid

    print("\n--- blend: (1-w) * momentum + w * two-stage (per-day z of each) ---")
    for regime, model_obj in models.items():
        for label, indices in windows.items():
            pred, valid = centered(model_obj, indices)
            base = mom[indices]
            for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
                mixed = pred.copy()
                for t in range(mixed.shape[0]):
                    v = valid[t]
                    if v.sum() < 100:
                        continue
                    a = pred[t][v]
                    b = base[t][v]
                    a = (a - a.mean()) / (a.std() + 1e-9)
                    b = (b - b.mean()) / (b.std() + 1e-9)
                    mixed[t][v] = (1 - weight) * b + weight * a
                key = f"blend_{regime}_{label}_w{weight}"
                results[key] = rank_ic(mixed, targets[1][indices], valid)
                print(f"  {regime:<7} {label} w={weight:<5} IC {results[key]['ic']}")

    n_params = sum(p.numel() for p in TwoStage(len(names), len(HORIZONS)).parameters())
    print(f"\nparameters {n_params}, independent training days {len(train_idx)}, "
          f"ratio {n_params / len(train_idx):.1f}")

    (HERE / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                                   default=float), encoding="utf-8")
    print(f"wrote {HERE / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
