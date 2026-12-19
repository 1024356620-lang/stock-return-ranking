# 股票收益截面预测：GRU建模与增量检验

**最新研究**　[GRU 双模型与四种排序损失对照](https://github.com/1024356620-lang/stock-return-ranking/tree/research/gru-dynamic-2026) · [聚宽回测曲线与结果（GRU 选股、商品期货）](https://github.com/1024356620-lang/stock-return-ranking/tree/research/gru-dynamic-2026/reports/joinquant)

基于7项量价特征和60条个股历史记录窗口，比较GRU回归与成对排序损失。当前版本恢复每日抽样训练，采用年度滚动划分、3种子预测集成、跨期标签清理，并新增费用后组合回测、简单基线及HAC/区块Bootstrap/Holm检验。

## 早期固定样本实验结果

**固定5日调仓、排序分数最高组（`model=gru_rank, group=5`），单边成本0.25%，2023-01-03—2026-09-30：**

| 累计收益 | 年化收益（252交易日） | 日频夏普 | 日频最大回撤 |
|---:|---:|---:|---:|
| **33.02%** | **8.24%** | 0.554 | **20.42%** |

这是最高分组的**绝对组合收益，不是超额收益或多空收益**。2026只覆盖至9月30日，不能当成完整年度实绩。

## 同口径基线与未胜出的结果

| 固定5日调仓方案，单边25bps | 累计收益 |
|---|---:|
| GRU排序，3种子集成 | 33.02% |
| GRU回归，3种子集成 | 44.14% |
| 低波动基线 | 27.32% |
| 同股票池等权 | 59.99% |

验证期选择调仓方案的结果也保留：GRU选定方案年化8.51%，匹配调仓规则的低波动12.88%、等权13.65%。**没有证据支持GRU持续优于简单基线。**24项预设年度费用后比较中，显著正增量（年度内Holm校正后p<0.05）为0项；这不等于证明模型永远无效。[完整比较](results/full_gru/summary.csv)、[配对检验](results/full_gru/paired_tests.csv)。

旧首页“10种子IC比较、不包含扣费组合收益”属于历史实验，不是当前三种子完整训练版。旧研究保留在 [README_legacy.md](README_legacy.md)；不混用轻量训练、原10种子IC与当前3种子集成业绩。

## 方法与技术实现

- 特征：1日收益、5/20期均线偏离、对数成交量比、换手率、振幅、20期波动率。60条记录窗口、64维单层GRU、均值池化、dropout0.2；缺记录时60条记录不必然等于60个统一交易日。
- 标签：未来5条个股记录的收盘收益；训练/验证按标签结束日期清除跨边界样本，标准化仅使用训练期。标签也不必然跨越恰好5个统一交易日。
- 每年训练期为2020年至评估年前两年，上一年验证；每天抽样至多100只，每日一次更新，最多50轮，验证RankIC连续10轮无改善早停。
- MSE与成对排序各使用种子0/1/2，全部保留。每个种子预测转为当日截面百分位后等权平均，不根据评估期收益挑种子。
- T日分数、下一可执行日开盘交易，年度重置的5日调仓日历；费用、现金、阻塞订单均进入组合账本。残差分析只剔除波动率和换手率排名的线性投影，不声称完整风险中性化。
- 对比低波动、低换手、等权；年度日收益差使用HAC、区块Bootstrap及年度内Holm校正，既报告收益也报告不显著的结论。

## 无需行情即可核验

```bash
python project.py report
python project.py verify
```

仅需Python标准库。重算当前公开组合的累计/年化收益、日频夏普、最大回撤，核对早期实验的33.02%/8.24%/20.42%与24项检验，验证发布文件哈希。它不重新训练，也不独立证明原始数据无偏。

- [当前组合日收益](results/current/daily.csv) / [当前汇总](results/current/summary.csv)
- [全方案、分组和成本结果](results/full_gru/summary.csv) / [逐日IC](results/full_gru/daily_rank_ic.csv)
- [验证期全部候选](results/full_gru/validation_grid.csv) / [每年选择](results/full_gru/validation_selections.json)
- [单种子结果](results/full_gru/seed_summary.csv) / [训练日志](training_records/) / [历史全链路核验](results/full_gru/verification.json)
- [固定训练协议](docs/FULL_TRAINING_PROTOCOL.json)

## 完整训练和评估

Python3.12。原运行使用 **PyTorch2.11.0+cu128、CUDA12.8**，见[实际环境记录](results/full_gru/runtime_check.json)；`requirements.txt`固定主要包版本，GPU包需选择与本机兼容的官方PyTorch安装源。换设备或库版本不保证逐位相同。

自行准备根目录 `seq_features.parquet` 与 `klines.pkl`。特征表至少包括`code,date,label_end,label_fwd5_ret`及上述7个特征；行情pickle为代码到DataFrame的映射，包含`date,open,high,low,close,volume,amount`。加载函数会核对特征收益、标签与行情是否一致。行情、逐股缓存及模型权重不公开，见[数据说明](docs/DATA_POLICY.md)。

```bash
pip install -r requirements.txt
python scripts/run_full_gru.py --year 2023 --device cpu --out runs/full_cpu
python scripts/run_full_gru.py --year 2024 --device cpu --out runs/full_cpu
python scripts/run_full_gru.py --year 2025 --device cpu --out runs/full_cpu
python scripts/run_full_gru.py --year 2026 --device cpu --out runs/full_cpu
python scripts/evaluate_full_gru.py --runs runs/full_cpu --out results/full_gru
python scripts/verify_full_gru.py --runs runs/full_cpu --out results/full_gru
python scripts/test_portfolio_upgrade.py
python scripts/test_full_gru.py
```

使用CUDA时改用`--device cuda --out runs/full_gpu`，并设置`CUBLAS_WORKSPACE_CONFIG=:4096:8`；后续评估/核验的`--runs`必须一致。同一运行目录不混用不同设备或配置。当前公开的`training_records/`仅为日志，不作为可续训checkpoint。

## 局限

静态300只股票样本、复权价格、成交条件代理与缺失数据限制仍存在；验证期同时用于早停和交易方案选择，存在复用。全部评估年份此前已经观察，属于探索性历史研究，不是新的前瞻样本外。不把费用后正收益、较高IC或单段优势等同于稳定Alpha。
