# CALCE L50 结果目录

[项目首页](../../README.md) · [当前报告](innovation_flow/report.md) · [复现指南](../../docs/guides/reproduce.md) · [历史实验索引](../../docs/experiments/README.md)

## 先选对版本

| 目录 | 内容 | 选型或主要权重 |
|---|---|---|
| [paired_capacity](paired_capacity/report.md) | 充放电容量矩阵，Excel 推理默认版本 | [权重](paired_capacity/selected/) · [对比图](paired_capacity/comparison.png) · [复核](paired_capacity/verification.json) |
| [paired_baselines](paired_baselines/report.md) | 统一矩阵输入的五模型比较、掩码监督和跨通道融合对照 | [逐步长指标](paired_baselines/tables/comparison.csv) · [相对原输入的变化](paired_baselines/tables/changes.csv) · [重放复核](paired_baselines/verification.json) |
| [capacity_flow](capacity_flow/report.md) | 直接从 CALCE 放电曲线预测，无需 HF1–HF8 | [权重](capacity_flow/selected/) · [对比图](capacity_flow/comparison.png) · [工作簿推理](../../docs/guides/inference.md#容量矩阵版) |
| [masked_flow](masked_flow/report.md) | 掩码流匹配、三种加权方式及等更新次数对照 | [入选权重](masked_flow/runs/sparse_prior/) · [统一监督对比](masked_flow/tables/shared_comparison.csv) · [复核](masked_flow/verification.json) |
| [tslib](tslib/report.md) | DLinear、iTransformer、TimeMixer 与现有模型的两种训练数据对照 | [选型](tslib/selection.json) · [五模型对比表](tslib/tables/comparison.csv) · [复核](tslib/verification.json) |
| [innovation_flow](innovation_flow/report.md) | **当前主实验**。新版与上版、两组 PatchTST 及消融的同窗口对比 | [pyramid_local](innovation_flow/runs/pyramid_local/) · [选型](innovation_flow/selection.json) |
| [innovation_flow/patchtst_shared](innovation_flow/patchtst_shared/) | 共享有效训练对，12 次附加 PatchTST 训练 | [H40 种子 0](innovation_flow/patchtst_shared/H40_seed0/) |
| [patchtst](patchtst/report.md) | 原 PatchTST 的选型、权重和与上版的比较 | [MS_medium](patchtst/runs/MS_medium/) · [来源](patchtst/source.json) |
| [lead_memory](lead_memory/report.md) | 上一版逐位置参考模型，当前实验的固定对照 | [relative@100](lead_memory/runs/relative_p0_e100/) · [选型](lead_memory/selection_field.json) |
| [dit_ablation](dit_ablation/report.md) | 早期速度场、锚点损失及历史注意力实验 | [support](dit_ablation/runs/velocity_anchor_adaptive/) |
| [baseline](baseline/report.md) | 最初的 12 次 L50 实验 | [原始运行目录](baseline/runs/) |

旧版报告的 7/8 指 `relative@100` 对原 PatchTST。新版报告的 8/8 指 `pyramid_local` 对各组 PatchTST 的四种长度、两项指标均值。按种子分别比较，新版相对原基线为 24/24，相对共享库对照为 23/24。

## 当前实验的表格和图

| 想查什么 | 文件 | 读取方式 |
|---|---|---|
| 各长度与总体改进 | [comparison.csv](innovation_flow/tables/comparison.csv) | 按 `H` 和 `metric` 读取，`mean` 表示四种长度等权均值 |
| 论文主图 | [PDF](innovation_flow/figures/comparison.pdf) · [PNG](innovation_flow/figures/comparison.png) | 误差线为三个种子的样本标准差 |
| 模型选型 | [selection.csv](innovation_flow/tables/selection.csv) · [selection.json](innovation_flow/selection.json) | 六个候选的验证结果及文件摘要 |
| 消融和区间表现 | [macro.csv](innovation_flow/tables/macro.csv) | 选择 `split=test`，按 `method` 对比，覆盖率为 0 至 1 的比例 |
| 步长、标准差和分位数 | [summary.csv](innovation_flow/tables/summary.csv) | 先筛选 `split`、`method`、`H` |
| 单次运行 | [by_seed.csv](innovation_flow/tables/by_seed.csv) | 增加 `seed`。同种子的两种方法才构成一组配对 |
| 误差分布 | [by_lead.csv](innovation_flow/tables/by_lead.csv) · [by_recording.csv](innovation_flow/tables/by_recording.csv) | 按预测位置或窗口索引中的来源文件拆分 |
| 训练数据与复核 | [pool.csv](innovation_flow/tables/pool.csv) · [verification.json](innovation_flow/verification.json) | 完整窗口数、共享库起点及有效目标对、权重重放差异 |

主表中 `new` 是当前模型，`previous` 是上一版。`no_transfer`、`no_lag`、`neither` 和 `strict` 分别表示去掉幅度迁移、去掉间隔尺度、两者均去掉和限制参考库。`fixed_gate` 与 `center_only` 是解析诊断。共享训练库对照在 `comparison.csv` 用列名 `PatchTST_shared`，在按方法分行的表中用 `PatchTST-shared`。

## 单次运行文件

以 [pyramid_local/H40_seed0](innovation_flow/runs/pyramid_local/H40_seed0/) 为例。`run.json` 记录训练配置、损失和验证结果，`model.pth` 保存权重，`evaluation.json` 记录测试结果和摘要。推理时需配套使用[对应步长的参考库](innovation_flow/banks/shared_H40.pth)和[训练标准化器](../../data/calce_L50/preprocessing/normalizer.joblib)。

| 模型 | 正式测试文件 | 预测字段 |
|---|---|---|
| 当前及上一版 AnchorTrendFlow | `test_iid.npz` | `samples`，沿样本轴取中位数 |
| 原 PatchTST 与共享库 PatchTST | `test_predictions.npz` | `prediction`，确定性点预测 |

验证集使用 `val_` 前缀。AnchorTrendFlow 另存的 `test_predictions.npz` 使用正负配对噪声，只用于诊断。各文件可通过 `battery_id`、`origin_cycle`、`target_cycles` 及 `reference` 核对是否为相同样本。
