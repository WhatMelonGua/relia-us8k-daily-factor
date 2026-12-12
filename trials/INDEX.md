# trials — 测试尝试总表（自动生成，勿手改）

> 由 `python tasks.py trials-index` 从各 `status.json` 生成。
> 并入标准见 `agent/INDEX.md`：四条全过才准搬进 `src/`。

| # | 尝试 | 状态 | 结论 | 变成 | ADR |
|---|---|---|---|---|---|
| 0001 | [`dilution-check`](./0001_dilution-check) | 留下 | 确认。k=21（当日事件数的中位）时 IC 只剩稠密版的 0.228，与 sqrt(21/494)=0.206 吻合；要让稀疏事件因子打平 126 日动量，每个事件的信号精度得高约 4.4 倍。 | — | ADR-001 |
| 0002 | [`news-window-coverage`](./0002_news-window-coverage) | 留下 | 确认。63 个交易日回看覆盖 95.2% 的 (股票×日) 单元格、中位 490/494 只；90 日以上饱和于 491。所以「稠密」可以完全由 filings 自己实现，不需要外部变量。 | — | ADR-001 |
| 0003 | [`data-profile`](./0003_data-profile) | 留下 | 8-K 本体几乎全是同一套 SEC 封面样板（12,688/12,691），真正信息在 EX-99 新闻稿；2.02 有 99% 带新闻稿、5.02 只有 42%。喂全篇给编码器是浪费算力。 | — | — |
| 0004 | [`stage0-baselines`](./0004_stage0-baselines) | 留下 | 252 日动量最强（IC 0.02548），超过 126 日的 0.01759。所以真正要打过的线是 0.0255，不是 0.018。旧的 21/63/126 基线数字出自有 bug 的一次性脚本，已作废。 | — | ADR-001, ADR-007 |

## 数字

- **0001 dilution-check**: dense_ic_k494=0.01757, ic_k21=0.004, ratio_k21=0.228, sqrt_k_over_n_k21=0.206
- **0002 news-window-coverage**: window_63_tickers_per_day=490, window_63_cell_coverage=0.952, window_5_tickers_per_day=93, universe=494
- **0003 data-profile**: train_filings=12691, test_filings=6036, companies=499, sectors=11, train_chars_millions=252.7, median_doc_chars=5966, cover_page_share=0.99976, item_202_exhibit_share=0.99, item_502_exhibit_share=0.42
- **0004 stage0-baselines**: mom21_ic=-0.00843, mom63_ic=0.00784, mom126_ic=0.01759, mom252_ic=0.02548, mom252_stability=0.1229, mom252_turnover=0.005

---
_共 4 条；0 条已并入，0 条弃用。_
