# MEMORY — 记忆索引（每次任务的第一入口）

> **规则：任何任务开始前先读本文件，按下面的路由表去取，不要凭印象。**
> 任务结束前，按 §4 的"收尾"把该更新的更新掉。
> 本文件只做**索引**，不存结论——结论在各自的文件里，避免多处副本互相漂移。

---

## 1. 路由表：我要回答什么 → 读哪里

| 我要回答的问题 | 读 | 关键节 |
|---|---|---|
| 规则允许 / 禁止什么？交什么？ | `RULES.md` | §1 规则原文 · §3 要交什么 |
| 现在做到哪了？下一步做什么？ | `STATE.md` | 全部（很短） |
| 为什么是这么设计的？能不能改？ | `DECISIONS.md` | 找到对应 ADR，**先读它的"后果"** |
| 这个数字是多少？有证据吗？ | `FACTS.md` | 按主题；每条都带出处 |
| 这个坑是不是踩过？ | `PITFALLS.md` | 搜症状关键词 |
| 某个想法试过没有？结果如何？ | `trials/INDEX.md` | 结论列 + "数字"列 |
| 某段代码 / 某个目录在哪？ | `INDEX.md` | 目录地图 |
| 提交前要检查什么？ | `RULES.md` §5 + `docs/submission-checklist.md` | 全部 |
| 上一个会话留下了什么未完成？ | `STATE.md`「进行中」+「下一步」 | |
| 编码模型 / 外部数据集怎么申报？ | `RULES.md` §1 第 3 条 + `DECISIONS.md` ADR-003 | |
| 缓存为什么不能直接用？ | `data/cache/MANIFEST.json` + `PITFALLS.md` P-04 | |

## 2. 开工前的 60 秒检查

1. 读本文件。
2. 读 `STATE.md` 的「下一步」——**按它写的做，别自己另起一条线**。
3. 看这次要动什么，对照下表先跑对应的护栏：

| 我要动 | 动手前必须先跑 / 必须做 |
|---|---|
| 时间对齐（`calendar.py`） | `python -m unittest tests.test_calendar -v` |
| 2026 相关任何事 | `DECISIONS.md` 追加 ADR + `RELEASE=1` 双钥匙 |
| 收益 / 标签（`labels.py`） | `python -m unittest tests.test_labels -v` |
| 文本抽取（`tone.py`） | 改完必须重建缓存（params hash 会变），再跑 `tests.test_tone_text` |
| 基线 / 对照 | 必须由 `src/` 管线生成（P-11 的教训） |
| 因子层（`factor.py`） | `python build_factor.py` + `python tasks.py verify` |

4. 如果结论要进 write-up，**现在就开一个 `trials/` 目录**，别等做完再补。

## 3. 这个记忆里的六份文件，各自管什么

| 文件 | 管什么 | 写入规则 |
|---|---|---|
| `MEMORY.md` | 索引本身 | 路由变了才改 |
| `RULES.md` | 外部规则原文（权威） | 只在重新核对规则页后更新，并改抓取日期 |
| `STATE.md` | 活的进度 | **每次会话结束前必须更新**，「下一步」写成具体动作 |
| `DECISIONS.md` | 已定的方案 | **只追加**；推翻旧决定 = 新写一条并标 `supersedes` |
| `FACTS.md` | 实测数字 | 测一次写一条，带证据路径 |
| `PITFALLS.md` | 踩过的坑 | 踩一次写一条，格式：症状 → 原因 → 规避 |

`trials/` 是第七份、但它是账本不是记忆：每次尝试一个目录，`tasks.py trials-index` 自动汇总。

## 4. 收尾（任务结束前逐条过）

- [ ] `STATE.md`：更新「已完成 / 进行中 / 下一步」，删掉过时表述
- [ ] 有新数字 → `FACTS.md`；有新坑 → `PITFALLS.md`；有改口径 → `DECISIONS.md` 加 ADR
- [ ] 做了实验 → `trials/NNNN_slug/`（`status.json` 写结论，失败也要写）
- [ ] `python tasks.py trials-index` 重新生成总表
- [ ] `python -m unittest discover -s tests -t .` 全绿
- [ ] 提交信息里写清"为什么"，不要只写"改了啥"

## 5. 记忆健康检查（怀疑记忆和现实脱节时跑）

```bash
python -m unittest discover -s tests -t .      # 行为护栏
python tasks.py verify                          # 产物能否逐字节重建
python tasks.py trials-index                    # 账本是否与 status.json 一致
python -c "import pathlib,subprocess; ..."      # 见下：编码自查
```

**编码自查**（P-18 的教训：中文被 shell 往返毁掉后，测试发现不了）：

```bash
python -c "
import re
from pathlib import Path
code = re.compile(r'\`[^\`]*\`')          # 行内代码是文档，不是数据
bad = []
for p in Path('agent').rglob('*.md'):
    text = code.sub('', p.read_text(encoding='utf-8'))
    if any(m in text for m in ['\u9225', '\u951b', '\u6d93']):
        bad.append(str(p))
print('mojibake:', bad or 'none')"
```

预期输出 `mojibake: none`。注意它会先剥掉行内代码——`PITFALLS.md` 的 P-18 里有一条
**故意保留的坏样本**（写在反引号里），如果不剥就会误报。**检查本身也要能通过自己的检查。**

## 6. 不要做的事

- ❌ 在 `MEMORY.md` 里复制结论——只留指针，否则多份副本必然漂移。
- ❌ 凭记忆回答"我们现在是不是已经……"，先查 `STATE.md`。
- ❌ 改 `RULES.md` 却不改抓取日期——它是对外部快照，日期就是它的可信度。
- ❌ 用 shell 的文本往返改含中文的文件（P-18）。
