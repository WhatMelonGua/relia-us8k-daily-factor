# Agent Index — relia.us-8k

> **给下一个会话的自己：从 `agent/MEMORY.md`（记忆索引 / 路由表）开始，不要先从代码读起。**
> 顺序：**`MEMORY.md`（索引，先看它）** → `RULES.md`（规则原文 + 每条在哪执行）→ `STATE.md`（下一步做什么）
> → `DECISIONS.md`（已定的事别推翻）→ `PITFALLS.md`（已验证的坑）→ `FACTS.md`（数据事实）
> → `../trials/INDEX.md`（试过什么、结果如何）。本文件是**项目导览**，讲清结构，不是任务入口。

## 一句话

把 499 家美国大公司 2024–2026 的 **18,727 份 8-K 备案**做成日频因子，预测**次日板块内相对收益**。
比赛：Relia Studio「Build a factor from company filings」，截止 **2027-01-07 23:59 (UTC+8)**。

## 三条不可违反的约束

> 完整规则原文与"每条在哪段代码里执行"的对照见 **`RULES.md`**。下面只是最常被违反的三条。

1. **2026-01-02 起是测试期，只能跑一次，且不得用其收益调参。**
   由 `src/guard.py` 在代码层强制：任何 ≥ `2026-01-02` 的 returns/outcome 默认抛 `LookaheadError`；
   只有 `RELEASE=1` 环境变量 + `--final` 才放行，并写 `docs/final_run.md`。
2. **因子 `date=d` 只能使用 16:00 ET(d) 之前公开的 filing 与价格。**
   时间对齐的唯一实现：`src/preprocess/calendar.py`。改它等于改全题口径，必须跑 `tests/test_calendar.py`。
3. **每个交易日至少覆盖 100 只股票。** 我们做 494/499（见 ADR-001）。

## 目录地图

| 路径 | 放什么 | 谁写 | 进 git |
|---|---|---|---|
| `raw/` | 官方数据包，**只读**，`score.py` 一字节不改 | 比赛方 | ✗ |
| `src/preprocess/` | 预处理源码：日历、解析、价格、特征、标签 | 我们 | ✓ |
| `src/preprocess/features/` | 事件特征：`tone.py`（FinBERT）已落地；items/numbers/reaction/slow 待做 | 我们 | ✓ |
| `src/preprocess/cache.py` | 昂贵缓存的清单与校验（params hash + commit + sha256） | 我们 | ✓ |
| `src/model/` | 模型源码：拟合、预测、三层合成 | 我们 | ✓ |
| `src/score/` | 评分源码：包官方 score.py、分段、拒绝 2026 | 我们 | ✓ |
| `data/{interim,processed,cache}/` | 预处理数据，全部可重建 | 流水线 | ✗ |
| `output/` | 输出数据：`factor.csv`、基线、图、日志 | 流水线 | 仅 `factor.csv` |
| `trials/` | 测试尝试工作台，出结论后并入 `src/` + `output/` | 我们 | ✓ |
| `tests/` | 钉住 `src/` 的行为 | 我们 | ✓ |
| `docs/` | 交付文档：write-up、提交清单 | 我们 | ✓ |
| `agent/` | 本记忆库：`MEMORY` 索引 · `RULES` 规则原文 · `INDEX` 导览 · `STATE` 进度 · `DECISIONS` ADR · `FACTS` 事实 · `PITFALLS` 坑 | 我们 | ✓ |
| `configs/` | `base.yaml`（实验）、`final.yaml`（冻结） | 我们 | ✓ |

## 代码去哪儿（生命周期）

```
想法 → trials/NNNN_slug/          临时实现，随便写，可以直接 import pandas
     ↓ 数跑出来、记 notes.md
     ↓ 值得留？重写成纯函数
   src/preprocess/ 或 src/model/   纯函数，输入 DF → 输出 DF，不藏 IO
     ↓ tests/ 加一个 test
     ↓ status.json 写 merged → 指向 src 路径
   大产物 → data/processed/ 或 output/
```

**四条晋升标准**（全过才准搬，缺第 4 条就会退化成"我记得它有用"）：
1. `trials/` 有记录，数对得上
2. 重写成纯函数
3. 有 test 钉住形状 + 一个已知值
4. **2024 训 / 2025 验上复现出同样的数**

`trials/` 里的 `trial.py` 并入后**保留**，它是证据。

## 约定

- 代码、目录、变量名全英文；文档中文（规则与评审是英文，write-up 最后单独翻）。
- trial 目录 `NNNN_slug`，零填充，字典序 = 时间序。
- 任何"改了口径"的改动都要先在 `DECISIONS.md` 追加一条 ADR，再动代码。
- 会话结束前**必须**更新 `STATE.md`，写"下一步三个具体动作"，不要写"继续优化"。
- `raw/score.py` 永远原样；我们只在 `src/score/evaluate.py` 里包一层。

## 阶段

当前：**phase-1 信号体检**（地基已通、FinBERT 编码已缓存；还没有最终因子）。
详见 `STATE.md`。
