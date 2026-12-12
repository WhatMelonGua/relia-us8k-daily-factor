# STATE — 当前状态

> 每次会话结束前更新本文件。**"下一步"必须是可执行的具体动作，不是"继续优化"。**
> 最后更新：2026-12-12

## 阶段

`phase-1 信号体检` → 地基（结构/数据/价格/日历/收益/评分）全通，FinBERT 编码已缓存，
**下一步是逐个信号家族量事件内 IC**，还没有最终因子。

## 已完成

| 事项 | 证据 |
|---|---|
| 数据摸底：18,727 份（train 12,691 / test 6,036）、499 只、11 板块 | `agent/FACTS.md` |
| 价格：499 只 2023-01-03→2026-12-01 复权收盘，484,874 行 | `data/prices.parquet` |
| 16:00 ET session 映射实现 + 13 个测试（含夏令时/周末/收盘后） | `src/preprocess/calendar.py`, `tests/test_calendar.py` |
| 次日收盘收益（板块内超额） | `src/preprocess/labels.py`, `data/processed/returns.csv` |
| 官方评分包装（分段 + 2026 门禁） | `src/score/evaluate.py` |
| 稠密基线（管线同源）：21/63/126/**252** 日动量 | `trials/0004`；252 日 **IC=0.0255** 是最强基线 |
| **稀疏稀释已实测**：k=21 时 IC 只剩稠密的 0.228 倍（≈sqrt(k/N)） | `trials/0001`，ADR-001 / ADR-007 |
| **新闻窗口覆盖已实测**：63 日窗口覆盖 490/494 只 | `trials/0002`，ADR-001 |
| 一命令重建通路（stage-0 稠密基线，逐字节可复现） | `python build_factor.py`，`python tasks.py verify` |
| **0003 四个探针复现通过**：迁移后 4/4 exit 0，数字与 FACTS 逐项一致 | `trials/0003_data-profile/reproduce.md` |
| **FinBERT 编码缓存**：18,727 份 → `p_pos/p_neg/p_neu` + 768d embedding，带 params/commit/sha256 | `trials/0005`，`data/cache/MANIFEST.json` |
| 文本窗口抽取 + 38 个测试（封面页/缩写切分/合规段落/展品标题） | `src/preprocess/features/tone.py`, `tests/test_tone_text.py` |

## 已纠正的错误

- **ADR-007**：ADR-001 里的稀释倍率 0.06 是坏的（基线出自有 bug 的一次性脚本），
  重测为 **0.228**。结论方向不变（必须稠密），但"结构性无效"的措辞已改为"需 4.4 倍事件精度"。
  规矩：**基线必须与管线同源**（PITFALLS P-11）。

## 进行中

无。上一个会话在讨论"信号家族体检"后停在这里。

## 下一步（按顺序，做完一个划掉一个）

1. **信号体检（不建最终因子）**：在 2024–2025 上测 8 个信号家族的单信号、事件内 IC
   （事件反应 / 指引语言 / 硬数字 / 语气 / item 结构 / 8-K-A / 硬负事件 / 5.02 细分），
   每个家族一个 `trials/` 目录。产出：一张"哪个真有边际"的表。
   语气先做两版对照：① `p_neg` 直接横截面（预期几乎没有，验证 P-12）
   ② `p_neg` 在 item 类型内部 z-score（这才是正确用法）。
2. **定 A / B 层**：按体检结果选信号，写进 `src/model/factor.py` 的 layer 分支。
   A 层（慢新闻状态）的窗口在 42 / 63 / 90 之间用 IC + turnover 一起选。
3. **检验增量**：必须报**与 252 日动量去相关后的增量 IC**。若 A 层只是在复刻动量，
   这条会立刻暴露出来。

## 阻塞 / 待定

- 仓库远程地址未配（`git remote` 空）。提交需要 Repository URL，截止前必须解决。
- write-up 语言未定（代码英文、文档先写中文，最后决定是否翻英）。

## 已知风险

- Yahoo `adjclose` ≠ 官方 Tiingo 复权价，本地 IC 与官方会有小幅差异，write-up 里要声明。
- 2026 一次都没跑过（正确状态）。跑之前必须 `DECISIONS.md` 追加 ADR。
