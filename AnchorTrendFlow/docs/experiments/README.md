# 历史实验与旧版命令

[项目首页](../../README.md) · [当前模型与全部对照](../../results/calce_L50/health_factors/innovation_flow/report.md) · [当前复现指南](../guides/health_factors.md)

以下实验保留各自的配置、报告与结果目录。除特别注明外，命令均从 AnchorTrendFlow 根目录运行。

## 上版逐步参考模型和原 PatchTST

| 版本 | 对应材料 | 在当前流程中的作用 |
|---|---|---|
| `lead_memory / relative@100` | [报告与运行命令](../../results/calce_L50/legacy/lead_memory/report.md#复现与复核) · [消融](../../results/calce_L50/legacy/lead_memory/tables/macro.csv) · [选型](../../results/calce_L50/legacy/lead_memory/selection_field.json) · [参考库](../../results/calce_L50/legacy/lead_memory/banks/) | 对比前后两版，核查训练库一致性 |
| `patchtst / MS_medium` | [报告与运行命令](../../results/calce_L50/health_factors/patchtst/report.md#复现) · [来源](../../results/calce_L50/health_factors/patchtst/source.json) · [权重](../../results/calce_L50/health_factors/patchtst/runs/MS_medium/) | 原 PatchTST 基线及共享训练库对照所用配置 |

## 早期 L50 基线与 DiT 消融

[最初基线报告](../../results/calce_L50/legacy/baseline/report.md) · [DiT 消融报告](../../results/calce_L50/legacy/dit_ablation/report.md) · [汇总](../../results/calce_L50/legacy/dit_ablation/tables/summary.csv) · [逐种子指标](../../results/calce_L50/legacy/dit_ablation/tables/all_metrics.csv) · [逐步误差](../../results/calce_L50/legacy/dit_ablation/tables/by_lead.csv) · [RMSE 图](../../results/calce_L50/legacy/dit_ablation/figures/rmse.pdf)

[DiT 消融结果目录](../../results/calce_L50/legacy/dit_ablation/)按方法保存权重和预测，各次运行配套使用 `model.pth` 和 `reference.pth`。`run.json` 记录配置、损失与指标，`train.log` 记录训练过程。以下名称仅适用于此轮实验。

| 方法 | 运行目录 | 含义 |
|---|---|---|
| `support` | [velocity_anchor_adaptive](../../results/calce_L50/legacy/dit_ablation/runs/velocity_anchor_adaptive/) | 本轮入选，速度场尺度分解与自适应锚点损失 |
| `base` | [original](../../results/calce_L50/legacy/dit_ablation/runs/original/) | 同设置原版 |
| `history_attention` | [history_attention](../../results/calce_L50/legacy/dit_ablation/runs/history_attention/) | 历史交叉注意力 |
| `scale` | [velocity_scale](../../results/calce_L50/legacy/dit_ablation/runs/velocity_scale/) | 速度场尺度分解 |
| `anchor` | [anchor_fixed](../../results/calce_L50/legacy/dit_ablation/runs/anchor_fixed/) | 固定锚点损失 |
| `both` | [velocity_anchor_fixed](../../results/calce_L50/legacy/dit_ablation/runs/velocity_anchor_fixed/) | 尺度分解与固定锚点损失 |
| `support_loss` | [anchor_adaptive](../../results/calce_L50/legacy/dit_ablation/runs/anchor_adaptive/) | 自适应锚点损失对照 |

10、20 步的自适应损失系数为 1，对应的 `both` 复用 `support`，`support_loss` 复用 `anchor`。七组方法共 72 次独立训练。[目录映射实现](../../scripts/legacy/dit_ablation/run_dit_ablation.py)

已有权重时，只需执行下列最后两条命令即可复核这轮消融并生成报告。若要补齐缺失运行，先按[数据说明](../../data/calce_L50/README.md)准备 L50 窗口。

~~~powershell
.\.venv\Scripts\python.exe scripts/legacy/baseline/run_calce_l50.py
.\.venv\Scripts\python.exe scripts/legacy/baseline/run_calce_l50.py --summarize
.\.venv\Scripts\python.exe scripts/legacy/baseline/report_calce_l50.py
.\.venv\Scripts\python.exe scripts/legacy/dit_ablation/run_calce_history_attention.py
.\.venv\Scripts\python.exe scripts/legacy/dit_ablation/run_dit_ablation.py
.\.venv\Scripts\python.exe scripts/legacy/dit_ablation/summarize_dit_ablation.py
.\.venv\Scripts\python.exe scripts/legacy/dit_ablation/report_dit_ablation.py
~~~

仅运行旧版 `support` 的 40 步、种子 0 时使用下列命令。

~~~powershell
.\.venv\Scripts\python.exe scripts/legacy/dit_ablation/run_dit_ablation.py --variants support --horizons 40 --seeds 0
~~~

## L16 与早期探索

[L16 方法记录](参考轨迹收缩实验.md)描述早期 16 步输入、20 步输出的预测后校正实验。当前 L50 主模型在参考注意力及速度场内部引入历史信息，未使用该输出校正步骤。[L16 结果](../../results/calce_L16/) · [历史脚本](../../scripts/legacy/l16/) · [探索与停用脚本存档](../../archive/)

~~~powershell
.\.venv\Scripts\python.exe scripts/legacy/l16/summarize_reference_shift.py
~~~

[L16 周期特征与标签](../../data/calce_L16/processed/)仍是 L50 窗口构建的上游输入。[路径解析](../../src/anchortrendflow/paths.py)兼容部分历史运行记录中的旧目录。
