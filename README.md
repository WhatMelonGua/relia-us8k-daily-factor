# relia.us-8k

把 499 家美国大公司的 **8-K 备案**变成日频因子，预测**次日板块内相对收益**。
比赛：[Relia Studio — Build a factor from company filings](https://relia.ai/studio?challenge=e232a294-5ab6-4ac8-a301-e46101bbfe2f)。

> 给协作者与 AI agent：**先读 [`agent/INDEX.md`](agent/INDEX.md)**，再读 `agent/STATE.md`。
> 那里有当前进度、已定的方案和踩过的坑。不要从代码读起。

## 数据包

`raw/` 不进版本库，从 HuggingFace 取：

```bash
huggingface-cli download relia-ai/us-8k-filings --repo-type dataset --local-dir raw
```

拿到后应该是：`filings_train.jsonl.gz`、`filings_test.jsonl.gz`、`companies.csv`、`score.py`、`README.md`。
`raw/score.py` 是官方评分脚本，**一个字节都不要改**。

## 环境

```bash
conda env create -f environment.yaml && conda activate relia-us8k
# 或者任意 venv：
python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
```

## 一命令重建

```bash
python build_factor.py                 # 训练窗口 → output/factor_train.csv（研究用）
```

交付用的测试期产物（**整个项目只允许跑一次**）：

```bash
RELEASE=1 python build_factor.py --period test --final     # → output/factor.csv
```

其余工具：

```bash
python -m src.cli labels        # 重建 data/processed/returns.csv（收益标签）
python -m src.cli tone --split train test   # FinBERT 编码 → data/cache/finbert/（需要 GPU 与 torch）
python -m src.score.evaluate    # 用官方 score.py 打分（分段 2024 / 2025，拒绝 2026）
python tasks.py trials-index    # 重新生成 trials/INDEX.md
python tasks.py check           # 校验一个 factor.csv 是否满足规则
python tasks.py verify          # 重建并逐字节比对，确认代码没和产物漂移
python tasks.py submission      # 打包 submission/
```

价格不在数据包里，`python build_factor.py --fetch` 会从 Yahoo 抓一次（缓存进 `data/cache/yahoo/`）。
`tone` 是唯一需要 `torch` 的命令；模型权重会下到 `data/cache/models/finbert/`（不走 HuggingFace
的 symlink 缓存，因为本机没有该特权），并把 revision 与哈希记进 `data/cache/MANIFEST.json`。

## 目录

| 路径 | 放什么 |
|---|---|
| `raw/` | 官方数据包（只读） |
| `src/preprocess/` | 预处理：日历、解析、价格、特征、标签 |
| `src/model/` | 模型：拟合、预测、三层合成 |
| `src/score/` | 评分：包官方 `score.py`、分段、拒绝 2026 |
| `data/` | 派生数据（可重建，不进 git） |
| `output/` | 产物：`factor.csv`、图、日志 |
| `trials/` | 测试尝试账本（含失败的） |
| `tests/` | 单元测试 |
| `docs/` | 交付文档：write-up、提交清单 |
| `agent/` | 项目记忆库：索引、状态、决策、事实、坑 |
| `configs/` | `base.yaml`（实验）、`final.yaml`（冻结） |

## 当前状态

**phase-0 地基完成**：数据、价格、日历、收益、评分回路全通，`factor.csv` 可由一条命令逐字节重建。
因子目前只有 C 层（稠密动量基线，252 日 IC 0.0255 是最强对照），**文本层 A/B 尚未开始**。

进度与下一步见 [`agent/STATE.md`](agent/STATE.md)。

## 诚实性

- 2026-01-02 起的测试期由 [`src/guard.py`](src/guard.py) 在代码层拦住：默认抛 `LookaheadError`，
  只有 `RELEASE=1` + `--final` 才放行，并写 [`docs/final_run.md`](docs/final_run.md)。
- 用到的模型与外部数据集逐条申报（含预训练截止期）见 [`docs/writeup.md`](docs/writeup.md)。
- 自评分用的是 Yahoo 复权价，与官方 Tiingo 会有小幅差异；本地数字只用于相对比较。
