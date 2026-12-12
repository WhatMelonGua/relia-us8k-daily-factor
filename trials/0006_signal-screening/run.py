"""Run the signal screening and print the table that decides what A/B layers get built.

    python trials/0006_signal-screening/run.py

Writes ``results.csv`` (the table) and ``metrics.json`` next to this file.

Columns, and what each answers:

    n          how many filings carry the signal (not how many events exist)
    ic_2024/25 rank IC among the event names that day -- is the signal *accurate*?
    t          mean IC / (std / sqrt(days)); |t| < 2 means indistinguishable from noise
    sparse     official score of the signal with 0 for every other name -- the ADR-001 check
    dense_5    official score after decaying with a 5-session half-life
    dense_63   same with a 63-session half-life (the A-layer design)
    control    seeded random scores, to read the noise floor
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import screening as sc  # noqa: E402
from src.model import factor as fm  # noqa: E402
from src.preprocess import filings, prices  # noqa: E402
from src.score import evaluate  # noqa: E402

HALFLIVES = (5, 63)
MAIN_ITEMS = ("2.02", "5.02", "1.01", "8.01", "7.01", "2.03", "5.07")
RARE_NEGATIVE = ("1.03", "3.01", "2.06", "1.05", "2.05", "2.04")
TRAIN_2024 = ("2024-01-02", "2024-12-31")
TRAIN_2025 = ("2025-01-02", "2025-12-31")
CONTROL_SEEDS = 5
MIN_DAYS = 20


def item_signal(events: pd.DataFrame, code: str) -> np.ndarray:
    return events["item_list"].map(lambda xs: 1.0 if code in xs else 0.0).to_numpy()


def main() -> int:
    # Train-only discipline: a filing accepted late on 2025-12-31 belongs to the
    # 2026-01-02 session, which is test period.  Drop it here -- the guard caught this
    # first, which is exactly what it is for (see notes.md).
    days = sc.trading_days()
    days = days[days <= pd.Timestamp("2025-12-31")]
    events = sc.load_events("train", days)
    events = events[events["session"] <= pd.Timestamp("2025-12-31")].reset_index(drop=True)
    outcomes = sc.load_outcomes()
    outcomes = outcomes[outcomes["date"] <= pd.Timestamp("2025-12-31")]
    tone = sc.load_tone("train")
    tone = events[["accession"]].merge(tone, on="accession", how="left")

    print(f"events: {len(events):,}  sessions: {events['session'].nunique()}  "
          f"tickers: {events['ticker'].nunique()}")

    signals: dict[str, pd.DataFrame] = {}

    for code in MAIN_ITEMS:
        signals[f"item:{code}"] = sc.panel_from(events, item_signal(events, code))
    signals["item:9.01-only"] = sc.panel_from(
        events, events["items"].map(lambda s: 1.0 if s.replace(" ", "") == "9.01" else 0.0))
    signals["item:8-K/A"] = sc.panel_from(events, (events["form"] == "8-K/A").astype(float))
    signals["rare-negative"] = sc.panel_from(
        events, events["item_list"].map(
            lambda xs: 1.0 if any(c in RARE_NEGATIVE for c in xs) else 0.0))

    signals["reaction"] = sc.reaction_panel(events, outcomes)
    for column in ("p_neg", "p_neu"):
        signals[f"tone:{column}"] = sc.panel_from(events, tone[column].to_numpy(float))
    signals["tone:polarity"] = sc.panel_from(
        events, (tone["p_pos"] - tone["p_neg"]).to_numpy(float))

    # Noise floor: the same pipeline on seeded random values.
    controls = []
    for seed in range(CONTROL_SEEDS):
        rng = np.random.default_rng(seed)
        controls.append(sc.panel_from(events, rng.normal(size=len(events))))

    universe = outcomes[["date", "ticker"]]
    ret_table = outcomes[["date", "ticker", "ret"]]
    sectors = filings.companies()

    # The bar: 252-day momentum, IC ~0.0255 on this window (trial 0004).
    wide = prices.trading_days(prices.wide_adjclose())
    wide = wide.loc[wide.index <= pd.Timestamp("2025-12-31")]
    momentum = fm.finalise(fm.momentum_layer(wide, 252))
    momentum = momentum[momentum["date"] <= pd.Timestamp("2025-12-31")][["date", "ticker", "value"]]
    momentum_score = evaluate.score(momentum, ret_table, sectors)["score (mean daily rank IC)"]
    print(f"reference: 252-day momentum dense IC = {momentum_score:+.5f}")

    def measure(panel: pd.DataFrame) -> dict:
        sparse = evaluate.score(sc.sparse_panel(panel, universe), ret_table, sectors)
        row = {"sparse": round(sparse["score (mean daily rank IC)"], 5)}
        for halflife in HALFLIVES:
            dense = sc.dense_panel(panel, days, halflife)
            result = evaluate.score(dense, ret_table, sectors)
            row[f"dense_{halflife}"] = round(result["score (mean daily rank IC)"], 5)
            if halflife == HALFLIVES[-1]:
                net = sc.residualise(dense, momentum)
                row["net_mom"] = round(
                    evaluate.score(net, ret_table, sectors)["score (mean daily rank IC)"], 5)
        return row

    rows = []
    for name, panel in signals.items():
        low24 = sc.event_ic(panel, outcomes, *TRAIN_2024)
        low25 = sc.event_ic(panel, outcomes, *TRAIN_2025)
        row = {
            "signal": name,
            "n": int((panel["value"].abs() > 0).sum()),
            "ic_2024": low24["ic"], "t_2024": low24["t"],
            "ic_2025": low25["ic"], "t_2025": low25["t"],
        }
        row.update(measure(panel))
        rows.append(row)
        print(f"  {name:<20} n={row['n']:>6}  ev24={str(row['ic_2024']):>8} "
              f"ev25={str(row['ic_2025']):>8}  sparse={row['sparse']:+.5f}  "
              f"d5={row['dense_5']:+.5f}  d63={row['dense_63']:+.5f}")

    # average the controls into one row
    control_rows = [measure(panel) for panel in controls]
    control = {k: round(float(np.mean([r[k] for r in control_rows])), 5) for k in control_rows[0]}
    control_ic = [sc.event_ic(panel, outcomes, *TRAIN_2024)["ic"] for panel in controls]
    rows.append({
        "signal": f"control:random(x{CONTROL_SEEDS})", "n": len(events),
        "ic_2024": round(float(np.mean(control_ic)), 5),
        "t_2024": None, "ic_2025": None, "t_2025": None, **control,
    })

    table = pd.DataFrame(rows).sort_values("dense_63", ascending=False)
    table.to_csv(HERE / "results.csv", index=False)
    print("\n" + "=" * 118)
    print(table.to_string(index=False))
    print(f"\nnoise floor (random x{CONTROL_SEEDS}): sparse={control['sparse']:+.5f}  "
          f"dense_5={control['dense_5']:+.5f}  dense_63={control['dense_63']:+.5f}  "
          f"net_mom={control.get('net_mom', float('nan')):+.5f}")
    print(f"reference (252d momentum): {momentum_score:+.5f}")

    # Horizon profile: a signal can reverse on day +1 and drift on days +2..+10.  That is
    # the difference between the B layer (short) and the A layer (slow), so measure it
    # rather than infer it from a signal number.
    print("\n--- event IC by horizon, cells are 2024 / 2025 ---")
    horizons = (1, 2, 3, 5, 10)
    header = "  " + f"{'signal':<18}" + "".join(f"{f'+{h}d':>15}" for h in horizons)
    print(header)
    horizon_rows = []
    for name in ("reaction", "tone:p_neg", "tone:polarity", "item:8.01", "item:2.02"):
        cells, record = [], {"signal": name}
        for horizon in horizons:
            a = sc.event_ic(signals[name], outcomes, *TRAIN_2024, horizon=horizon)
            b = sc.event_ic(signals[name], outcomes, *TRAIN_2025, horizon=horizon)
            cells.append(f"{str(a['ic']):>7}/{str(b['ic']):>7}")
            record[f"h{horizon}"] = {"ic_2024": a["ic"], "ic_2025": b["ic"]}
        print(f"  {name:<18}" + "".join(f"{c:>15}" for c in cells))
        horizon_rows.append(record)

    # p_neg within each item type: the P-12 check, reported where there is enough data
    print("\n--- tone:p_neg, event IC by primary item (P-12 check) ---")
    by_item = []
    tone_panel = signals["tone:p_neg"].merge(
        events[["session", "ticker", "primary_item"]], on=["session", "ticker"], how="left")
    for item in MAIN_ITEMS:
        subset = tone_panel[tone_panel["primary_item"] == item]
        low24 = sc.event_ic(subset[["session", "ticker", "value"]], outcomes, *TRAIN_2024)
        low25 = sc.event_ic(subset[["session", "ticker", "value"]], outcomes, *TRAIN_2025)
        enough = (low24["days"] or 0) >= MIN_DAYS and (low25["days"] or 0) >= MIN_DAYS
        by_item.append({"item": item, "n": len(subset),
                        "ic_2024": low24["ic"], "days_2024": low24["days"],
                        "ic_2025": low25["ic"], "days_2025": low25["days"],
                        "readable": bool(enough)})
        flag = "" if enough else "   <- too few days, ignore"
        print(f"  {item:<6} n={len(subset):>5}  ic24={str(low24['ic']):>8} "
              f"({low24['days']:>3}d)  ic25={str(low25['ic']):>8} ({low25['days']:>3}d){flag}")

    metrics = {
        "halflives": list(HALFLIVES),
        "momentum_reference": momentum_score,
        "horizon_profile": horizon_rows,
        "events": int(len(events)),
        "signals": rows,
        "tone_by_item": by_item,
        "control": control,
        "notes": (
            "event IC is measured only among names with an event that day; |t| < 2 is noise. "
            "sparse fills 0 for non-event names so every day is scored. "
            "dense_5 vs dense_63 differ because the decay horizon changes what is measured."
        ),
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    print(f"\nwrote {HERE / 'results.csv'} and metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

