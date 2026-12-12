# 提交清单

> 来自规则页（2026-12-12 读取）。逐条打勾。

## 数据与纪律

- [x] **只在 2024–2025 上拟合与调参**（`src/guard.py` 在代码层强制）
- [x] **因子 `date=d` 只用 16:00 New York time(d) 之前的 filing**
      （`src/preprocess/calendar.py`，`tests/test_calendar.py` 覆盖盘前/盘中/盘后/周末/夏令时）
- [x] **不用该时刻之后的价格或收益**
      （`labels.returns()` 先裁切再 shift，训练期最后一个交易日的标签直接丢弃而不是泄漏）
- [ ] **2026 只跑一次**（尚未跑；`docs/final_run.md` 会记录，必须有 ADR）
- [ ] 写出所有用到的模型与外部数据集，含预训练截止期（`docs/writeup.md` 第 4 节）

## 产物

- [x] 一行命令能重建：`python build_factor.py`
- [x] 能逐字节复现：`python tasks.py verify`
- [ ] `output/factor.csv` 覆盖 **2026-01-02 → 2026-11-30 的每个交易日**
- [ ] 每个交易日 **≥ 100 只**股票（我们做 ~494）
- [ ] `factor.csv` 无 NaN、无重复 `(date, ticker)`、列名为 `date,ticker,value`
      （`python tasks.py check` 一条命令校验）

## 仓库

- [ ] 公开可访问的 Repository URL
- [ ] README 里写明重建命令
- [ ] `factor.csv` 与生成它的代码在同一个仓库
- [ ] 一页 write-up（`docs/writeup.md`）：想法、训练年与 2026 分数、失败尝试
- [ ] 环境可复现（`environment.yaml` + `requirements.txt`）

## 提交前最后一遍

```bash
python -m unittest discover -s tests -t .     # 测试全绿
python tasks.py check --factor output/factor.csv
python tasks.py verify --factor output/factor.csv --config configs/final.yaml --period test
python tasks.py submission
```

⚠️ 最后一条之前，确认 `docs/final_run.md` 里只有**一次**测试期运行记录。
