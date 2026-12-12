# trial 0005 — FinBERT 编码

## 假设

`ProsusAI/finbert`（BERT-base，知识截止 ≤2019，合规，见 ADR-003）能读懂 8-K 新闻稿，
`p_neg` 能把明显坏消息和明显好消息分开。如果它连手检的极端样本都分不开，后面怎么聚合都没用。

## 做法

1. 每份 filing 选一份文档：优先 EX-99 展品（99.1 > 99 > 其他），否则用 8-K 正文。
2. 8-K 正文先剥 SEC 封面样板与签名页尾（trial 0003：12,688/12,691 是同一套样板）。
3. 组窗口：标题 + 头 3 句 + 最多 10 句含数字/指引关键词的句子，截 1200 字符。
4. FinBERT 前向（fp16，batch 32，max_length 256），取
   - `p_pos / p_neg / p_neu`（[CLS] logits 的 softmax）
   - mean-pooled 最后一层隐状态（768-d），留给之后「冻结 embedding + LightGBM 浅层头」
5. 存 parquet + npy，并把 params hash / git commit / sha256 写进 `data/cache/MANIFEST.json`。

## 结果

| | train | test |
|---|---|---|
| 编码份数 | 12,691 | 6,036 |
| 窗口字符 中位 / p10 / p90 | 931 / 280 / 1200 | ~930 / ~280 / 1200 |
| 文档来源 | exhibit 7,834 / body 4,857 | exhibit ~3,900 / body ~2,100 |
| 近空窗口（<50 字符） | 59（0.46%） | — |

吞吐：RTX 2050（4GB，fp16，batch 32）约 **4 万份/小时**，全量 18,727 份约 9 分钟。
（原本按纯 CPU 估的 2–4 小时，实际快一个数量级。）

## 三个抓到的问题（都修了）

### 1. safe harbor 样板污染窗口 —— 9.7% → 0.03%

关键词表里有 `expect / anticipate / forecast`，于是把新闻稿结尾的法律免责段落也吸进了窗口。
典型：Allstate 的巨灾损失公告、Apollo 的季报，窗口末尾都是 "This news release contains
forward-looking statements that anticipate results based on our estimates..."。

**FinBERT 于是在给律师打分，而不是给季度打分。**

修法：在第一个合规段落处截断；若该段落之前不足 80 字符，判定整篇是免责声明（CF Industries
的 slides 备份就是），返回空并回退到 8-K 正文。

### 2. 句子切分在缩写上误切

`U.S.` / `D.R.` / `Jan.` 被当成句末，产生 `Horton of $947.4 million` 这种碎片。
修法：切分前把常见缩写遮起来，切完还原。

### 3. 展品标题重复

真实数据常写成 `EX-99 Exhibit 99 FOR IMMEDIATE RELEASE Net sales of ...`，标题前缀是两段。
原来只剥一段，标题就丢了。修法：循环剥到不再匹配。

## 合理性检查（这是本 trial 的价值）

`p_neg` 最高的 6 份（train）：KMB、DOW、GIS、NSC、DHI、SWK —— **全是业绩公告**，
而且确实都是净销售下滑、大额 charge、GAAP 亏损的那几季（DOW 净销售 −10%、NSC 1.5 亿诉讼 charge、
SWK GAAP EPS −1.84）。`p_neg` 最低的 6 份全是并购/合资公告（EQIX 150 亿美元 JV、
IP 收购 DS Smith、AMCR 合并）。方向完全合理。

## 一个必须记住的坑（写进 PITFALLS）

**`p_neg` 的极端值被 2.02 业绩公告系统性占据。** 这不奇怪：业绩稿数字最密、下滑/亏损/减记词最多。
但这意味着 **`p_neg` 不是一个跨 item 类型可比的"好坏消息"轴**，它部分在度量
"提到了多少听起来负面的数字"。

→ 下游用它的正确姿势是**在 item 类型内部比较**（或与 item 哑变量交互），不要拿它直接横截面排序。
这条会成为 phase-1 信号体检的一个必查项。

## 结论

- 文本窗口可以安全喂给 FinBERT，19k 份的编码成本只有几分钟，可以放心重跑。
- 缓存带 params hash + sha256，参数一改就会拒绝加载（PITFALLS P-04 的落地）。
- 语气信号的真实预测力**没有**在本 trial 里测——那是 phase-1 的事。
