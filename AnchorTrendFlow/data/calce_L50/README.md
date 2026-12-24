# CALCE L50 数据说明

[项目首页](../../README.md) · [复现指南](../../docs/guides/health_factors.md) · [数据处理协议](processed/protocol.json) · [训练参考库代码](../../src/anchortrendflow/data/lead_bank.py)

## 数据范围

原始工作簿位于 `E:\CodeDir\BatteryDir\dataset\CALCE`。输入连续 50 个循环的 SOH、HF1 至 HF8，按一个循环的步幅滑动，锚点为最后一个已观测循环。以下为[完整窗口数](processed/window_counts.csv)。

| 用途 | 电池 | 10 步 | 20 步 | 30 步 | 40 步 |
|---|---|---:|---:|---:|---:|
| 训练 | CS2_35、CS2_36 | 601 | 297 | 142 | 54 |
| 验证 | CS2_37 | 266 | 117 | 61 | 21 |
| 测试 | CS2_38 | 225 | 127 | 71 | 26 |

## 处理记录

1. [核验脚本](../../scripts/data/audit_calce_l50.py)按文件摘要核对 104 份原始工作簿。[工作簿清单](audit/verified_workbooks.csv)和[采集段统计](audit/segments.csv)保留源文件信息。
2. [窗口构建脚本](../../scripts/data/prepare_calce_l50.py)复用 [L16 目录的周期级特征与标签](../calce_L16/processed/)。该目录同时是 L50 的上游数据来源。核验工作簿只检查文件一致性，不会从 Excel 重新提取健康因子。
3. 历史缺失值只允许使用同一电池此前最多 3 个循环内的有效值。额外补值共 [298 条记录](processed/additional_history_repairs.csv)。保留[处理后的周期特征](processed/cleaned_cycle_features.csv)和独立的[真实评价标签](processed/evaluation_labels.csv)。锚点及目标要求真实有效。
4. [标准化器](preprocessing/normalizer.joblib)仅在四种步长训练历史合并去重后的 [1,326 行](preprocessing/normalizer_fit_rows.csv)上拟合。验证、测试和新电池推理复用这一份文件。

## 区分窗口和参考库

- **完整窗口**允许跨采集段，要求同一电池、历史特征完整、预测目标全部有效。[严格同段窗口计数](audit/strict_window_counts.csv)只用于说明旧规则的限制。
- **共享参考库**只用 CS2_35、CS2_36。每个预测位置单独核对该参考起点与目标是否同段、真实有效，且目标循环已在四种长度的原训练标签中出现。一个起点可以只提供部分位置。训练查询时排除同一块电池的参考。
- **严格参考库消融**直接采用对应长度的完整训练窗口。这里的“严格”指限制参考数据范围，和上面的“严格同段窗口计数”是两个独立条件。[完整窗、共享库和可用目标对数量](../../results/calce_L50/health_factors/innovation_flow/tables/pool.csv)

## 如何追溯一个样本

先在[窗口索引](processed/window_index.csv)中按 `sample_id` 取出电池、历史周期、预测起点和目标周期，再用同一编号查询[逐窗口文件来源](processed/window_sources.csv)。按 `battery_id`、`cycle` 关联特征和标签即可回查每个循环。被排除的样本及原因见[拒绝记录](processed/rejected_windows.csv)。
