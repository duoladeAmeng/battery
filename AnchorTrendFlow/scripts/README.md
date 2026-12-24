# 实验脚本索引

[项目首页](../README.md) · [复现顺序和命令](../docs/guides/reproduce.md) · [推理示例](../docs/guides/inference.md) · [结果目录](../results/calce_L50/README.md)

在项目根目录运行脚本。当前模型由 [run_innovation_flow.py](paper/run_innovation_flow.py) 配置。两版模型共用的[训练、采样和推理函数](../src/anchortrendflow/experiments/lead_memory.py)可直接通过 Python 包导入。

## 容量矩阵版

**充放电矩阵**　[准备曲线](data/prepare_capacity.py)时加 `--paired`。接着运行[验证选型、训练和重放](paper/run_paired_capacity.py)与[复核和绘图](paper/summarize_paired_capacity.py)。[Excel 预测](paper/predict_capacity.py)默认使用充放电版本。[结果与复现步骤](../results/calce_L50/paired_capacity/report.md)

**统一输入的对照实验**　[重训四个对照及两种融合版](baseline/run_paired.py) · [重训三种监督或参考范围的主模型](paper/run_paired_comparison.py) · [加载权重并复核](baseline/summarize_paired.py) · [绘图](baseline/plot_paired.py) · [统一工作簿推理](baseline/predict_paired.py) · [结果与命令](../results/calce_L50/paired_baselines/report.md)

**初版放电矩阵**

[从工作簿准备曲线](data/prepare_capacity.py) · [验证集选择检索设置](paper/select_capacity.py) · [训练和重放](paper/run_capacity.py) · [复算和绘图](paper/summarize_capacity.py) · [直接读取 Excel 预测](paper/predict_capacity.py) · [实验报告和运行命令](../results/calce_L50/capacity_flow/report.md)

## 不完整目标的掩码监督

[训练候选与对照](paper/run_masked_flow.py) · [锁定选型和测试](paper/evaluate_masked_flow.py) · [复核与汇总](paper/summarize_masked_flow.py) · [生成图表](paper/plot_masked_flow.py) · [采样敏感性](paper/check_masked_sampling.py)

使用 [masked_flow 复现命令](../results/calce_L50/masked_flow/report.md#复现与推理)运行这一组独立实验。原主模型及外部对照的训练命令保持不变。

## 当前实验

| 步骤 | 脚本 | 主要作用 |
|---|---|---|
| 数据核验 | [audit_calce_l50.py](data/audit_calce_l50.py) | 比对外部工作簿和已归档特征的 SHA-256，统计采集段长度 |
| 数据准备 | [prepare_calce_l50.py](data/prepare_calce_l50.py) | 复用周期级特征，建立 L50 窗口、来源清单与标准化器 |
| 候选训练 | [run_innovation_flow.py](paper/run_innovation_flow.py) | 6 个配置 × 4 种长度 × 3 个种子，共 72 次训练 |
| 验证与消融 | [evaluate_innovation_flow.py](paper/evaluate_innovation_flow.py) | 锁定验证集选型，`--controls` 补齐四组消融，`--test` 评估锁定模型 |
| 共享训练库对照 | [run_patchtst_shared.py](baseline/run_patchtst_shared.py) | 沿用原 PatchTST 配置，在共享库有效训练位置计算损失 |
| 复核 | [summarize_innovation_flow.py](paper/summarize_innovation_flow.py) | 核对样本和权重，重新推理，汇总主结果、对照与消融 |
| 绘图 | [plot_innovation_flow.py](paper/plot_innovation_flow.py) | 从汇总表生成 PNG 和 PDF |

## DLinear、iTransformer 和 TimeMixer

[运行与选型](baseline/run_tslib.py) · [复核和汇总](baseline/summarize_tslib.py) · [制图](baseline/plot_tslib.py) · [五模型对比及运行命令](../results/calce_L50/tslib/report.md#实现和复核)

使用 run_tslib.py --shared 可依次完成完整训练窗口实验和共享训练库对照。保留已有 AnchorTrendFlow 与 PatchTST 结果，统一在 [tslib](../results/calce_L50/tslib/) 保存新增实验。

## 固定对照和历史脚本

| 实验 | 入口 | 保存位置 |
|---|---|---|
| 原 PatchTST | [训练及选型](baseline/run_patchtst.py) · [与上一版对比](baseline/summarize_patchtst.py) | [patchtst](../results/calce_L50/patchtst/) |
| 上版逐步参考模型 | [上一版训练入口](legacy/lead_memory/run_lead_memory.py) · [评估](legacy/lead_memory/evaluate_lead_memory.py) · [汇总](legacy/lead_memory/summarize_lead_memory.py) · [绘图](legacy/lead_memory/plot_lead_memory.py) | [lead_memory](../results/calce_L50/lead_memory/) |
| 早期 DiT 组件消融 | [历史注意力](legacy/dit_ablation/run_calce_history_attention.py) · [训练](legacy/dit_ablation/run_dit_ablation.py) · [汇总](legacy/dit_ablation/summarize_dit_ablation.py) · [报告](legacy/dit_ablation/report_dit_ablation.py) | [dit_ablation](../results/calce_L50/dit_ablation/) |
| 最初 L50 基线 | [运行](legacy/baseline/run_calce_l50.py) · [报告](legacy/baseline/report_calce_l50.py) | [baseline](../results/calce_L50/baseline/) |
| L16 历史实验 | [单次训练](train_calce.py) · [历史脚本](legacy/l16/) | [calce_L16](../results/calce_L16/) |

[通用训练入口](train_calce.py)默认使用 L16 数据。旧配置使用 L50 时需显式传入 `--data-root data/calce_L50`。当前论文模型通过上表的专用入口运行。

## 旧命令迁移

当前主模型和外部对照的命令保持不变。旧命令只需按下表替换目录，脚本名和命令行参数不变。

| 旧位置 | 现在的位置 |
|---|---|
| `paper/` 下的上一版逐步参考模型脚本 | [legacy/lead_memory/](legacy/lead_memory/) |
| `paper/` 下的 DiT 消融和历史注意力脚本 | [legacy/dit_ablation/](legacy/dit_ablation/) |
| `baseline/` 下的早期 CALCE L50 训练及报告脚本 | [legacy/baseline/](legacy/baseline/) |
| 旧 L16 专用脚本目录 | [legacy/l16/](legacy/l16/) |

Python 调用方可直接导入公共推理函数，使用方法见[完整示例](../docs/guides/inference.md)。

~~~python
from anchortrendflow.experiments.lead_memory import predict_history
~~~
