# 探针复现记录

**复现时间**：2026-12-12
**触发原因**：结构迁移（`explore/` → `trials/0003_data-profile/`）与基线纠错（ADR-007）之后，
确认这一批探针仍然可跑、且数字与 `agent/FACTS.md` 一致——否则 FACTS 就是过期的，后面所有判断都要重来。

## 怎么跑

```bash
cd <repo root>                      # 探针用相对路径，必须在仓库根目录跑
python trials/0003_data-profile/trial_profile.py
python trials/0003_data-profile/trial_sectors.py
python trials/0003_data-profile/trial_text.py
python trials/0003_data-profile/trial_sessions.py
```

依赖：`trial_profile.py` 只用标准库；其余三个需要 `pandas`（见 `requirements.txt`）。
`trial_sessions.py` 还需要 `data/prices.parquet`（先跑一次 `python build_factor.py --fetch` 或直接 `build_factor.py`）。

## 结果：4/4 通过，数字全对

| # | 探针 | exit | 说明 |
|---|---|---|---|
| 1 | `trial_profile.py` | 0 | 规模、条目分布、文档类型、时间分布 |
| 2 | `trial_sectors.py` | 0 | 板块分布、ticker 覆盖、各样本文本 |
| 3 | `trial_text.py` | 0 | 各 item 类型正文结构、样板页占比、证物覆盖率 |
| 4 | `trial_sessions.py` | 0 | 16:00 ET 映射下的事件密度 |

### 与 FACTS.md 的逐项对照

| 指标 | FACTS.md | 本次复现 | |
|---|---|---|---|
| train filings | 12,691 | 12,691 | ✓ |
| test filings | 6,036 | 6,036 | ✓ |
| 公司数 / 板块数 | 499 / 11 | 499 / 11 | ✓ |
| train 覆盖 ticker | 494 | 494 | ✓ |
| train 全文 | 252.7M 字符 | 252.7M | ✓ |
| test 全文 | 125.2M 字符 | 125.2M | ✓ |
| 文档长度 中位/均值 | 5,966 / 11,068 | 5,966 / 11,068 | ✓ |
| 文档长度 p90 | 30,000（截断） | 30,000 | ✓ |
| 8-K 本体长度中位 | 4,558 | 4,558 | ✓ |
| 含 `FORM 8-K` 的 8-K 本体 | 12,688 / 12,691 | 12,688 / 12,691 | ✓ |
| 2.02 带 EX-99 | 99% | 99% | ✓ |
| 7.01 / 8.01 / 5.02 / 1.01 带 EX-99 | 86 / 60 / 42 / 25 % | 86 / 60 / 42 / 25 % | ✓ |
| item 9.01 / 2.02 / 8.01 / 7.01 / 5.02 | 10,149 / 4,146 / 3,228 / 2,947 / 2,496 | 同左 | ✓ |
| 16:00Z 之前的占比 | 37.9% | 37.9% | ✓ |
| UTC 小时双峰 | 10–13Z 与 20–22Z（20Z 3,925） | 同左 | ✓ |
| train / test 的有事件 session 数 | 501 / 230 | 501 / 230 | ✓ |
| 每日有事件的股票数 中位 | 21 | 21 | ✓ |
| p10 / p90 / max | 11 / 42 / 89 | 11 / 42 / 89 | ✓ |
| 事件密度 | 4.93% | 4.93% | ✓ |

板块分布（Industrials 83 / IT 76 / Financials 76 / Health Care 59 / Cons Disc 48 /
Cons Staples 33 / Real Estate 30 / Utilities 30 / Materials 24 / Energy 21 / Comm Svcs 19）
与 top item 组合也逐项吻合。

## 一个口径差异（不影响结论）

`trial_sessions.py` 用 `data/prices.parquet` 里**全部出现过的交易日**当日历；
管线用 `prices.trading_days()`（要求当天 ≥300 只股票有 bar，再 ffill 3 天）。
两者给出的 train / test session 数都是 **501 / 230**，所以本文和 FACTS 的结论不受影响。
但正式口径以 `src/preprocess/calendar.py` + `prices.trading_days()` 为准——
探针是**摸底**，不是生产路径。

## 结论

`agent/FACTS.md` 的数字仍然可信，探针在迁移后仍可独立运行。
若以后某个数字对不上，先怀疑数据包变了或价格面板变了，再怀疑 FACTS。
