# STATE — 当前状态

> 每次会话结束前更新本文件。**"下一步"必须是可执行的具体动作，不是"继续优化"。**
> 最后更新：2026-12-12

## 阶段

`phase-1 信号体检` → 地基（结构/数据/价格/日历/收益/评分）全通，FinBERT 编码已缓存，
信号体检第一轮已跑完。**还没有最终因子。**

## 已完成

| 事项 | 证据 |
|---|---|
| 数据摸底：18,727 份（train 12,691 / test 6,036）、499 只、11 板块 | `agent/FACTS.md` |
| 价格：499 只 2023-01-03→2026-12-01 复权收盘，484,874 行 | `data/prices.parquet` |
| 16:00 ET session 映射 + 13 个测试（含夏令时/周末/收盘后） | `src/preprocess/calendar.py`, `tests/test_calendar.py` |
| 次日收盘收益（板块内超额），先裁切后 shift | `src/preprocess/labels.py`, `tests/test_labels.py` |
| 官方评分包装（分段 + 2026 门禁） | `src/score/evaluate.py` |
| 稠密基线（管线同源）：21/63/126/**252** 日动量 | `trials/0004`；252 日 **IC=0.0255** 是最强基线 |
| 稀疏稀释已实测：k=21 时 IC 只剩稠密的 0.228 倍（≈sqrt(k/N)） | `trials/0001`，ADR-001 / ADR-007 |
| 新闻窗口覆盖已实测：63 日窗口覆盖 490/494 只 | `trials/0002`，ADR-001 |
| 一命令重建通路（stage-0 稠密基线，逐字节可复现） | `python build_factor.py`，`python tasks.py verify` |
| 0003 四个探针复现通过：迁移后 4/4 exit 0，数字与 FACTS 逐项一致 | `trials/0003_data-profile/reproduce.md` |
| FinBERT 编码缓存：18,727 份 → `p_pos/p_neg/p_neu` + 768d embedding | `trials/0005`，`data/cache/MANIFEST.json` |
| 文本窗口抽取 + 测试（封面页/缩写切分/合规段落/展品标题） | `src/preprocess/features/tone.py`, `tests/test_tone_text.py` |
| 信号体检第一轮：13 个信号 × 事件内 IC / 稀疏 / 稠密 / 去动量增量 + 噪声地板 | `trials/0006`，`results.csv` |
| 规则原文落点 + 逐条执行对照 | `agent/RULES.md` |
| 任务输入输出说明 PPT（12 页） | `docs/task_io.pptx`（由 `docs/build_deck.py` 生成） |

## 第一轮的硬结论（别忘）

- **没有一个单信号打过 252 日动量（0.0255）。** `reaction` 的稠密分数 0.0107，去动量后只剩 0.0021。
- **`reaction` 的 1 日反转 2024 很强（−0.074, t=−4.2），2025 消失（−0.013, t=−0.7）。** 不可当基石。
- **噪声地板**：dense_63 随机 0.0012，去动量随机 0.0001；单信号要求 |t|≥2 且两年同号。
- 度量陷阱见 P-15 / P-16 / P-17（必须中心化、衰减会改符号、地板要实测）。

## 已纠正的错误

- **ADR-007**：ADR-001 里的稀释倍率 0.06 是坏的（基线出自有 bug 的一次性脚本），
  重测为 **0.228**。结论方向不变（必须稠密），"结构性无效"的措辞已改为"需 4.4 倍事件精度"。
  规矩：**基线必须与管线同源**（P-11）。
- **本次**：`agent/STATE.md` 曾被 PowerShell 的 `Get-Content | Set-Content` 往返写成乱码并合并了多行
  （UTF-8 被按 ANSI 读写）。已用写工具重建；教训见 P-18：**不要用 shell 文本往返改含中文的文件**。

## 进行中

无。信号体检第一轮已完成（trial 0006），结论见上。

## 下一步（方案已定，见 ADR-009 / ADR-011）

**保底已完成**（2026-12-12）：`docs/writeup.md` 写成实稿、提交通道用合成 2026 文件验证通过
（229 个 session、499 只/天、能打包）。**现在随时可交**：`configs/final.yaml` = 12-1 动量，
自评分 0.0317 / 0.0256。

**创新（进行中）**：唯一的已知增量是新闻覆盖层（+0.0015），但生产实现复现不出 trial 信号
（0.015 vs 0.039，ADR-010）。下一步：

1. **逐字段比对** `trials/0007_learned-model/features.py::build_events` 与
   `src/model/news.py::event_table` 的产出（同一 accession 的 17 个特征是否逐一相等），
   特别是 `reaction` 的来源（labels 的 ret_excess vs 从价格现算）和去重口径（12,680 vs 12,194）。
2. 修好后重跑 trial 0012 的 λ 扫描，确认能复现 0.0311/0.0272。
3. 能复现才恢复 `configs/final.yaml` 的两层结构；不能复现就保持单层并如实写。

## 已知阻塞

- 2026 **0 次**运行（正确状态）。跑之前：`docs/final_run.md` 为空、ADR 已写、`tasks.py check` 通过。

## 阻塞 / 待定

- **Repository URL 未配**（`git remote` 为空）。规则页把它列为必填项，截止前必须解决。
- **Work title / Short summary / Documentation URL 全部未准备**（提交表单的另外三项）。
- write-up 语言未定（代码英文、文档先写中文，最后决定是否翻英）。
- 完整规则原文与逐条执行情况见 `agent/RULES.md`。

## 已知风险

- Yahoo `adjclose` ≠ 官方 Tiingo 复权价，本地 IC 与官方会有小幅差异，write-up 里要声明。
- 2026 一次都没跑过（正确状态）。跑之前必须 `DECISIONS.md` 追加 ADR。


