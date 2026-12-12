# 提交清单

> **规则原文与出处见 [`agent/RULES.md`](../agent/RULES.md)**（从比赛页面摘录，2026-12-12）。
> 提交前请重新打开规则页核对——这份清单是派生件，规则页才是权威。

## 数据与纪律

- [x] **只在 2024–2025 上拟合与调参**（`src/guard.py` 在代码层强制，`tests/test_guard.py`）
- [x] **因子 `date=d` 只用 16:00 New York time(d) 之前的 filing**
      （`src/preprocess/calendar.py`，`tests/test_calendar.py` 覆盖盘前/盘中/盘后/周末/夏令时）
- [x] **不用该时刻之后的价格或收益**
      （`labels.returns()` 先裁切再 shift；`tests/test_labels.py` 用一段 2026 的异常收盘价钉住这条）
- [ ] **2026 只跑一次**（尚未跑；`docs/final_run.md` 会记录，跑之前必须加 ADR）
- [ ] 写出所有用到的模型与外部数据集，含预训练截止期（`docs/writeup.md` 第 4 节）

## 产物

- [x] 一行命令能重建：`python build_factor.py`
- [x] 能逐字节复现：`python tasks.py verify`（对比 `configs/final.yaml`）
- [x] **提交通道已验证**（用形状正确的合成 2026 文件跑 `tasks.py check` + `submission`）：
      229 个 session 全覆盖、499 只/天、打包出 `factor.csv + src/ + configs/ + README`
- [ ] `output/factor.csv` 覆盖 **2026-01-02 → 2026-11-30 的每个交易日**（待唯一一次运行）
- [ ] 每个交易日 **≥ 100 只**股票（我们做 ~494；合成验证时是 499）
- [ ] `factor.csv` 无 NaN、无重复 `(date, ticker)`、列名为 `date,ticker,value`
      （`python tasks.py check` 一条命令校验）

## 提交表单（三个必填项，全部还没准备）

规则页明确要交：**Work title · Short summary · Repository URL · Documentation URL**。

- [ ] **Work title**——展示用的标题，未起草
- [ ] **Short summary**——展示用的短摘要，未起草
- [ ] **Repository URL**——`git remote` 仍为空，必须先建远程仓库
- [ ] **Documentation URL**——write-up 放仓库内还是单独托管（暂定仓库内 `docs/writeup.md`），语言中/英未定
- [ ] **一人一份，截止前可替换，以最后一次为准**——换版本前先确认旧版不会被误当成最终版

## 仓库

- [ ] 公开可访问的 Repository URL
- [ ] README 里写明重建命令
- [ ] `factor.csv` 与生成它的代码在同一个仓库
- [ ] 一页 write-up（`docs/writeup.md`）：想法、训练年与 2026 分数、失败尝试
- [x] 环境可复现（`environment.yaml` + `requirements.txt`）
- [ ] 代码可被评审运行（会被读、被重跑；见规则页最后一条）

## 提交前最后一遍

```bash
python -m unittest discover -s tests -t .     # 测试全绿
python tasks.py check --factor output/factor.csv
python tasks.py verify --factor output/factor.csv --config configs/final.yaml --period test
python tasks.py submission
```

⚠️ 最后一条之前，确认 `docs/final_run.md` 里只有**一次**测试期运行记录，
并且 `agent/DECISIONS.md` 里有一条记录这次放行的 ADR。
