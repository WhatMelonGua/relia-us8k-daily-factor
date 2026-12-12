# trials — 测试尝试总表（自动生成，勿手改）

> 由 `python tasks.py trials-index` 从各 `status.json` 生成。
> 并入标准见 `agent/INDEX.md`：四条全过才准搬进 `src/`。

| # | 尝试 | 状态 | 结论 | 变成 | ADR |
|---|---|---|---|---|---|
| 0001 | [`dilution-check`](./0001_dilution-check) | 留下 | 确认。k=21（当日事件数的中位）时 IC 只剩稠密版的 0.228，与 sqrt(21/494)=0.206 吻合；要让稀疏事件因子打平 126 日动量，每个事件的信号精度得高约 4.4 倍。 | — | ADR-001 |
| 0002 | [`news-window-coverage`](./0002_news-window-coverage) | 留下 | 确认。63 个交易日回看覆盖 95.2% 的 (股票×日) 单元格、中位 490/494 只；90 日以上饱和于 491。所以「稠密」可以完全由 filings 自己实现，不需要外部变量。 | — | ADR-001 |
| 0003 | [`data-profile`](./0003_data-profile) | 留下 | 8-K 本体几乎全是同一套 SEC 封面样板（12,688/12,691），真正信息在 EX-99 新闻稿；2.02 有 99% 带新闻稿、5.02 只有 42%。喂全篇给编码器是浪费算力。 | — | — |
| 0004 | [`stage0-baselines`](./0004_stage0-baselines) | 留下 | 252 日动量最强（IC 0.02548），超过 126 日的 0.01759。所以真正要打过的线是 0.0255，不是 0.018。旧的 21/63/126 基线数字出自有 bug 的一次性脚本，已作废。 | — | ADR-001, ADR-007 |
| 0005 | [`finbert-tone-encoding`](./0005_finbert-tone-encoding) | 留下 | 能分开。p_neg 最高的一批全是净销售下滑/大额 charge/GAAP 亏损的业绩公告，最低的全是并购/合资/监管批准。过程中修掉三个抽取缺陷：safe harbor 样板的污染从 9.7% 降到 0.03%、缩写误切、展品标题重复。但 p_neg 的极端值被 2.02 系统性占据，只能按 item 类型内部比较（P-12）。 | `src/preprocess/features/tone.py` | ADR-003 |
| 0006 | [`signal-screening`](./0006_signal-screening) | 留下 | 没有一个单信号打过 252 日动量（0.0255）。最强的 reaction（dense_63 0.0107）去掉动量后只剩 0.0021；按「\|t\|>=2 且两年同号」标准全员落榜。reaction 的 1 日反转 2024 很强（t=-4.2）但 2025 消失，不可当基石。另发现两个度量陷阱：稀疏因子必须全集填 0（否则 score.py 只算最忙的日子），零填充会制造群体赌注（信号进因子前必须中心化）。 | — | ADR-001, ADR-007 |
| 0007 | [`learned-model`](./0007_learned-model) | 留下 | 有信号，但太窄。S0 的冲激响应在 2024 上有 t=4.4 的效应、因子 IC 0.0295，2025 变成 0.00009——2024 的事件后漂移在 2025 消失。S1 文本投影 CV R²≈0，2025 的 0.0325 与 2024 OOF 0.015 不一致，不可信。S2 GBM 给出 2025 事件 IC 0.0477（t=3.0，对照 −0.0114），且删掉价格反应后纯文本仍有 0.0392（t=2.63）——第一个真信号，且不是价格反转换壳。但零填充到 494 只后只剩 0.0080，衰减 5/21 日后归零或转负：预测力只活在事件后第 1 天。瓶颈从「有没有信号」变成「信号宽度不足」。 | — | ADR-001, ADR-002 |
| 0008 | [`news-state-grid`](./0008_news-state-grid) | 弃用 | 不成立。四个格子在 2024 和 2025 之间没有一条同号且 \|t\|>2：最强的格子 good\|weak 从 2024 的 −0.200%（t=−2.99）变成 2025 的 +0.003%（t=0.04）。价格方向的对照组也一样（up\|weak 2024 −0.265 t=−3.52 → 2025 −0.021 t=−0.28）。换成更贴原意的文本状态口径更弱。关键诊断：2025 不是死年——252 日动量在 2024/2025 分别是 0.0276/0.0234，离散度和事件反应幅度两年相当，所以不稳定的责任在事件效应本身，不在年份。因此不该按原计划搭四块架构。 | — | ADR-002 |
| 0009 | [`structural`](./0009_structural) | 弃用 | 都不通过跨年闸门。外溢：文本极性 −0.0038(2024) → +0.0134(2025) 反号；价格反应 −0.0254(t=−2.45, 2024) → −0.0085(t=−0.72, 2025) 同号但 2025 不显著，本质仍是 1 日反转的传播。题材拥挤：极性 spread +0.075(2024) → −0.005(2025)，反应 spread +0.019 → −0.023，全部反号。附带发现：原始 embedding 余弦相似度中位 0.941（每份业绩稿都彼此相像），用 2024 均值中心化后降到 0.734，中心的差别本身就说明未中心化的相似度测的是「这是不是新闻稿」而不是「题材是否拥挤」。 | — | ADR-002 |
| 0010 | [`combine`](./0010_combine) | 留下 | λ ∈ [0.1, 1.0] 同时改善两年，方向一致，稳定性也一起上升——这是整个项目里唯一一个跨年同向为正的新闻效应。但增量只有 +0.0016（2024 +0.0001，2025 +0.0016），远低于事先定的 0.004 门槛。所以：新闻确实加了一点东西，但那点东西不足以改变「这个因子主要是动量」这个事实。最终取 λ=0.5。 | — | ADR-009 |
| 0011 | [`price-zoo`](./0011_price-zoo) | 留下 | 9 个因子的符号在两年全部一致。12-1 动量（skip 21）在两年都优于普通 12 个月动量（0.0317/0.0256 vs 0.0276/0.0234）。ridge 组合（2024 拟合）给 0.0321/0.0256、stability 0.191/0.122，但权重被共线性搞得很怪（12-1 拿负权重、高波拿正权重），且 IC 与单用 12-1 相当——不值得为 +0.0001 增加 9 个参数。采用 12-1 作底仓。 | `src/model/factor.py` | ADR-009 |
| 0012 | [`refit-combine`](./0012_refit-combine) | 留下 | 三条底仓中 mom12_1 最好（0.03126/0.02564）。叠加新闻：λ∈[0.1,1.0] 同时改善两年，λ=0.5 得 0.03109/0.02715。combo 底仓的 IC 相当但 stability 更高（0.196/0.137 vs 0.172/0.128）——因 2026 只有一次机会，选更简单、更可解释的 mom12_1。 | — | ADR-009 |
| 0013 | [`base-variants`](./0013_base-variants) | 弃用 | 三个变体都更差：板块内相对化 base 0.03086/0.02522，风险调整 0.02969/0.02372，都不如原始 mom12_1 的 0.03126/0.02564。λ 曲线在 0.5–0.875 之间很平（2025 0.02715–0.02723），取 λ=0.5（平台中部，且 2024 更高）。 | — | ADR-009 |
| 0014 | [`skip-sweep`](./0014_skip-sweep) | 留下 | 是平滑单峰，不是尖刺：skip 0→0.02346、5→0.02459、10→0.02486、15→0.02476、**21→0.02564**、31→0.02171、42→0.01946（2025，λ=0）。2024 同形状。21 落在峰顶且符合经典 12-1 动量，因此采用 skip=21。最终 mom12_1 + λ=0.5 新闻 = 0.03109/0.02715（trial 0012）。 | `src/model/factor.py` | ADR-009 |
| 0015 | [`price-ml`](./0015_price-ml) | 弃用 | 两条路都是负收益，0.035 用这条路到不了。13 个单因子里 mom12_1 仍是最好的（0.0317/0.0256），没有一个超过它；3 个因子（max5_21、ma_gap、beta）两年反号直接不可用。ridge 组合 10 个因子反而更差（0.0262/0.0208）——弱的因子把强的稀释掉了。GBM 是教科书级过拟合：样本内 0.0681（动量的 2.6 倍）、样本外 0.0083，崩了 8 倍。结论：底仓已经到顶，0.035 只能来自真正的新信号，不能来自更多因子或更大模型。 | — | ADR-011 |
| 0016 | [`trajectory`](./0016_trajectory) | 弃用 | 假设被推翻。变化量翻转得比水平值更厉害：tone_change +0.0281→−0.0003、polarity_change −0.0315→+0.0020、length_change +0.0086→−0.0018，全部反号。保持同号的（tone_trend、gap_days、gap_ratio、prior_filings_90d、item_changed）量级都在 0.009 以下、\|t\|<1.9，是噪声。零个特征通过闸门。有量级的仍是有量级的那两个水平值（p_neg 与 polarity），而它们已知受 item 类型污染、且只覆盖 25 只/天。结论：缺的不是聚合器（更强的头、记忆网络），是内容——轨迹里没有额外信息。 | — | ADR-012 |

## 数字

- **0001 dilution-check**: dense_ic_k494=0.01757, ic_k21=0.004, ratio_k21=0.228, sqrt_k_over_n_k21=0.206
- **0002 news-window-coverage**: window_63_tickers_per_day=490, window_63_cell_coverage=0.952, window_5_tickers_per_day=93, universe=494
- **0003 data-profile**: train_filings=12691, test_filings=6036, companies=499, sectors=11, train_chars_millions=252.7, median_doc_chars=5966, cover_page_share=0.99976, item_202_exhibit_share=0.99, item_502_exhibit_share=0.42
- **0004 stage0-baselines**: mom21_ic=-0.00843, mom63_ic=0.00784, mom126_ic=0.01759, mom252_ic=0.02548, mom252_stability=0.1229, mom252_turnover=0.005
- **0005 finbert-tone-encoding**: train_filings=12691, test_filings=6036, embedding_dims=768, window_chars_median_train=863, near_empty_train=54, boilerplate_before_pct=9.7, boilerplate_after_pct=0.03, throughput_per_hour=40000, mean_p_neg_train=0.106, mean_p_neg_test=0.085
- **0006 signal-screening**: noise_floor_dense63=0.00118, noise_floor_net_mom=9e-05, momentum_252_ic=0.02548, reaction_event_ic_2024=-0.07371, reaction_t_2024=-4.22, reaction_event_ic_2025=-0.01295, reaction_t_2025=-0.68, reaction_dense63=0.01067, reaction_net_mom=0.0021, tone_p_neg_event_ic_2024=0.02521, tone_p_neg_event_ic_2025=0.03069, tone_p_neg_net_mom=0.00015, best_net_mom_signal=item:8-K/A 0.01541 (n=240, t<1), families_clearing_bar=0
- **0007 learned-model**: s0_kernel_ic_2024=0.0295, s0_kernel_ic_2025=9e-05, s0_cells_total=16, s0_cells_t_gt_2=7, s1_cv_mse=0.0003215, s1_y_variance=0.0003213, s1_event_ic_2025=0.0325, s1_event_ic_2024_oof=0.01504, s1_permutation_floor_2025=0.01128, s2_event_ic_2025=0.04774, s2_event_ic_t=3.0, s2_floor_event_ic_2025=-0.01138, s2_text_only_event_ic_2025=0.03922, s2_text_only_t=2.63, s2_dense_2025=0.008, s2_decay5_2025=-0.00283, s2_decay21_2025=-0.00451, momentum_252_ic=0.02548
- **0008 news-state-grid**: usable_events_with_causal_cut=11916, a_goodweak_2024_h1_pct=-0.2, a_goodweak_2024_t=-2.99, a_goodweak_2025_h1_pct=0.003, a_goodweak_2025_t=0.04, c_upweak_2024_h1_pct=-0.265, c_upweak_2024_t=-3.52, c_upweak_2025_h1_pct=-0.021, c_upweak_2025_t=-0.28, cells_passing_gate=0, momentum_ic_2024=0.02757, momentum_ic_2025=0.02339, dispersion_2024=0.016, dispersion_2025=0.0176, abs_reaction_2024=0.0239, abs_reaction_2025=0.0242
- **0009 structural**: spillover_polarity_ic_2024=-0.00375, spillover_polarity_ic_2025=0.01337, spillover_reaction_ic_2024=-0.02536, spillover_reaction_t_2024=-2.45, spillover_reaction_ic_2025=-0.0085, spillover_reaction_t_2025=-0.72, theme_spread_polarity_2024=0.0748, theme_spread_polarity_2025=-0.005, theme_spread_reaction_2024=0.0189, theme_spread_reaction_2025=-0.0226, heat_median_raw=0.941, heat_median_centred=0.734, angles_passing_gate=0
- **0010 combine**: ic_pure_momentum_2024=0.02628, ic_pure_momentum_2025=0.02311, ic_lambda_0_5_2024=0.0264, ic_lambda_0_5_2025=0.02473, gain_on_weaker_year=0.00162, best_lambda=0.5, lambdas_improving_both_years=0.1 - 1.0, pre_registered_threshold=0.004
- **0011 price-zoo**: mom12_2024=0.02757, mom12_2025=0.02339, mom12_1_2024=0.0317, mom12_1_2025=0.0256, combo_2024=0.0321, combo_2025=0.02564, features_same_sign_both_years=9
- **0012 refit-combine**: best_base=mom12_1, lambda_0_5_2024=0.03109, lambda_0_5_2025=0.02715, lambda_0_2024=0.03126, lambda_0_2025=0.02564, news_gain_2025=0.00151
- **0013 base-variants**: mom12_1_2024=0.03126, mom12_1_2025=0.02564, sector_2024=0.03086, sector_2025=0.02522, riskadj_2024=0.02969, riskadj_2025=0.02372, chosen_lambda=0.5
- **0014 skip-sweep**: skip_0_2025=0.02346, skip_10_2025=0.02486, skip_21_2025=0.02564, skip_31_2025=0.02171, skip_42_2025=0.01946, chosen_skip=21
- **0015 price-ml**: mom12_1_2024=0.0317, mom12_1_2025=0.0256, ridge_2024=0.02624, ridge_2025=0.02075, gbm_in_sample_2024=0.06805, gbm_out_of_sample_2025=0.00832, gbm_overfit_ratio=8.2, features_total=13, features_sign_flip=3, target_2025=0.035, achieved_2025=0.0256
- **0016 trajectory**: tone_change_2024=0.02812, tone_change_2025=-0.00025, polarity_change_2024=-0.03149, polarity_change_2025=0.00199, length_change_2024=0.00861, length_change_2025=-0.00182, p_neg_level_2024=0.02348, p_neg_level_2025=0.03145, polarity_level_2024=-0.0316, polarity_level_2025=-0.02009, features_tested=8, features_passing_gate=0

---
_共 16 条；0 条已并入，5 条弃用。_
