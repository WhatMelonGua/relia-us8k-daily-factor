# RULES — 比赛规则的唯一落点

> **这是外部内容的摘录，不是我们的推断。**
> 抓取时间：2026-12-12（Asia/Shanghai）。来源：
> - 简介页 <https://relia.ai/studio?challenge=e232a294-5ab6-4ac8-a301-e46101bbfe2f>
> - 规则页 <https://relia.ai/studio?challenge=e232a294-5ab6-4ac8-a301-e46101bbfe2f&view=rules>
>
> ⚠️ **提交前必须重新打开这两个链接核对一遍**：规则可能变，这份摘录只是当时快照。
> 下面凡是引号内都是原文，未改写。

---

## 1. 规则页原文（Rules）

> - Fit and tune on the training filings (2024 and 2025) only. The 2026 filings are the test: run your finished method on them once.
> - The value for a date may use only filings accepted by the SEC before 16:00 New York time on that date. Nothing later, and no prices, returns or other data from after that moment.
> - A language model that may already know what happened after a date counts as later data. Name every model and outside dataset you use.
> - Give a value for at least 100 stocks on every trading day from 2026-01-02 to 2026-11-30.
> - Submit a repository that holds factor.csv (date,ticker,value for the test period) and the code that produced it from the pack, with one command that rebuilds the file.
> - One submission per person. You can replace it until the deadline and the last one counts.
> - Your code stays yours. By submitting you allow it to be run and reviewed for this challenge, and the shortlist to be published.

## 2. 评分标准原文（Evaluation）

> Submissions are reviewed after the deadline. Relia scores your factor.csv with score.py on the test period, 2026-01-02 to 2026-11-30. The official returns are computed from Tiingo end-of-day adjusted closes (adjusted for splits and dividends), from each day's close to the next trading day's close. Your own prices may differ slightly from these. What counts:
> 1. **Score**: the mean daily rank correlation between your factor and next-day returns inside each sector.
> 2. **Stability**: the score divided by how much it moves from day to day, and the share of days above zero.
> 3. **An honest test**: the test returns are public, so the code is read and rerun for the leading entries. A factor that used later data, or was tuned on the test period, is removed.
> 4. **The write-up**: what you tried first, what did not work, and why you think the factor holds. Relia publishes the shortlist with the results.

## 3. 要交什么（What to submit）

> - Work title · Short summary — **Required**
> - Repository URL — **Required**
> - Documentation URL — **Required**
>
> In the repository, include a README with the command that rebuilds factor.csv. Attach a short write-up (one or two pages): the idea behind the factor, your score on the training years and on 2026, and what you tried that failed.

## 4. 赛道信息

| 项 | 值 |
|---|---|
| 主办 | Relia（Quant Finance） |
| 截止 | **2027-01-07 23:59 (UTC+8)** |
| 形式 | Solo（一人） |
| 奖品 | 无奖金；前三名在 Relia 上展示 |
| 数据包 | <https://huggingface.co/datasets/relia-ai/us-8k-filings> |
| 题面一句话 | 把 8-K 文本变成「每只股票每个交易日一个数」，预测次日板块内相对收益 |

## 5. 每条规则 → 在哪段代码里执行

| 规则 | 执行位置 | 证据 | 状态 |
|---|---|---|---|
| 只用 2024–2025 拟合调参 | `src/guard.py` `TEST_START`；`trials/0006` 显式剔除映射到 2026-01-02 的事件 | `tests/test_guard.py`（8 例） | ✅ |
| `date=d` 只用 16:00 ET(d) 之前的 filing | `src/preprocess/calendar.py` | `tests/test_calendar.py`（13 例，含夏令时/盘后/周末） | ✅ |
| 不用该时刻之后的价格/收益 | `labels.returns()` **先裁切再 shift**；`build_factor.build()` 先 clip 再加层 | `tests/test_labels.py`（用一段 2026 的异常收盘价钉住；含"去掉裁切就会爆"的反证） | ✅ |
| 申报所有模型与外部数据集（含截止期） | `docs/writeup.md` 第 4 节；`data/cache/MANIFEST.json` 记 revision + sha256 | ADR-003 | 🟡 待补全 |
| 每个交易日 ≥100 只 | `tasks.py check`；`build_factor.main()` 超线打警告 | `python tasks.py check` | ✅ |
| 仓库 + 一条命令重建 | `build_factor.py` | `python tasks.py verify` 逐字节复现 | ✅ |
| 2026 只跑一次 | `src/guard.py` + `docs/final_run.md` 时间戳 | 至今 0 次（正确状态） | ✅ 未使用 |
| 代码可被运行与评审 | `environment.yaml` / `requirements.txt` / `tasks.py submission` | 打包会先跑 `check` | ✅ |
| 一人一份、可替换、以最后一次为准 | **无代码可执行，纯人工** | — | 🟡 见 `docs/submission-checklist.md` |

## 6. 还没处理的事（诚实清单）

1. **Repository URL 未配**：`git remote` 为空，提交表单的第一项没法填。
2. **Documentation URL 未定**：write-up 放仓库内还是单独托管（Notion/GitHub Pages），语言中/英未定。
3. **Work title / Short summary 未起草**：这两项是必填的展示文案，需要单独想。
4. ~~**"no prices after the moment" 没有直接测试**~~ —— **已闭合**（2026-12-12）：
   新增 `tests/test_labels.py`，构造一段末行为 2026 年异常收盘价的面板，
   断言 `returns(..., end="2025-12-31")` 只输出到 2025-12-30、且标签里不含 999 的影响；
   另有一个反向用例证明"去掉裁切就会爆"，防止测试本身失效。
5. **官方价格是 Tiingo**，我们自评分用 Yahoo（ADR-006）。本地分数只能做相对比较，write-up 要声明。
