# CALCE 上的 PatchTST 与 AnchorTrendFlow 对比

> **对比版本**　本文的 AnchorTrendFlow 为上一版 relative@100。当前 pyramid_local 与原 PatchTST、共享训练库 PatchTST 的结果见[新版对比报告](../innovation_flow/report.md)。

在 CS2_38 测试电池上，按四个预测长度等权，PatchTST 的 RMSE 为 **0.8195**，MAE 为 **0.6572**。AnchorTrendFlow 的对应数值为 **0.6848** 和 **0.4616**，分别降低 **16.43%** 和 **29.76%**。AnchorTrendFlow 在 8 项点预测指标中有 7 项更低。40 步 RMSE 由 PatchTST 领先，且三个种子方向一致。

## 测试结果

误差单位为 SOH 百分点，越低越好。表中为三个种子的均值和样本标准差。每种长度计算所有已接受窗口、所有预测位置的误差，再跨种子平均。

| 预测步长 | 窗口数 | PatchTST RMSE | AnchorTrendFlow RMSE | PatchTST MAE | AnchorTrendFlow MAE |
|---:|---:|---:|---:|---:|---:|
| 10 | 225 | 0.6025 ± 0.0132 | **0.4108 ± 0.0036** | 0.4508 ± 0.0092 | **0.2777 ± 0.0029** |
| 20 | 127 | 0.8252 ± 0.0045 | **0.5951 ± 0.0147** | 0.6610 ± 0.0029 | **0.3960 ± 0.0088** |
| 30 | 71 | 0.9727 ± 0.0794 | **0.8209 ± 0.0125** | 0.7834 ± 0.0702 | **0.5468 ± 0.0081** |
| 40 | 26 | **0.8775 ± 0.0136** | 0.9124 ± 0.0012 | 0.7336 ± 0.0144 | **0.6260 ± 0.0049** |

![测试集两项误差随预测长度的变化](figures/comparison.png)

[矢量图](figures/comparison.pdf) · [逐项降幅](tables/comparison.csv) · [各模型汇总](tables/summary.csv) · [各个种子](tables/all_metrics.csv) · [逐预测位置](tables/by_lead.csv) · [绝对误差分布](tables/absolute_errors.csv)

### 为什么 40 步结果不同

对每个种子的 26 × 40 个预测位置计算绝对误差分布，再跨种子平均。AnchorTrendFlow 在多数位置误差较小，较大的误差拉高了 RMSE。

| 方法 | 绝对误差中位数 | 绝对误差第 95 百分位 | 超过 2 个百分点的占比 | 这些位置占总平方误差的比例 |
|---|---:|---:|---:|---:|
| PatchTST | 0.6743 | 1.6472 | 1.51% | 9.90% |
| AnchorTrendFlow | 0.4070 | 2.0320 | 5.35% | 47.80% |

窗口高度重叠。40 步的 26 个起点仅来自四个采集文件，不能将 1,040 个位置视作相互独立的样本。四个长度使用不同数量的窗口。将所有长度限制在相同的 26 个起点后，PatchTST 的平均 RMSE / MAE 为 0.7616 / 0.6242，AnchorTrendFlow 为 0.6752 / 0.4719。

## 数据范围与可比性

使用项目中已核验的 [CALCE L50 数据](../../../../data/calce_L50/processed/protocol.json)。训练使用 CS2_35 和 CS2_36，验证使用 CS2_37，测试使用 CS2_38。各长度的训练窗口分别为 601、297、142、54，验证窗口分别为 266、117、61、21。数据哈希、原始 SOH 标签、电池标识、起点和所有目标周期均已逐项核对。[核验记录](verification.json)

主表对比两个方法各自的完整流程。两者使用相同的输入窗口和实测目标。PatchTST 的每个模型只读取对应预测长度的完整训练窗口。AnchorTrendFlow 的主版本还会重用训练电池在其他预测长度下已监督的有效标签。比较相同训练窗口范围时应同时报告下表中的严格参考库版本。

| 方法 | 测试平均 RMSE | 测试平均 MAE | 说明 |
|---|---:|---:|---|
| PatchTST | 0.8195 | 0.6572 | 验证集选定的九通道模型 |
| PatchTST-S | 0.8366 | 0.6744 | 沿用相同超参数，只用 SOH 输入 |
| PatchTST-default | 0.8629 | 0.7020 | 采用本地库默认网络宽度和训练参数 |
| AnchorTrendFlow-strict | 0.8772 | 0.6263 | 参考库只使用同长度完整窗口 |
| AnchorTrendFlow | 0.6848 | 0.4616 | 已有 relative@100 模型，共享训练电池参考库 |

相对 PatchTST，严格参考库版 AnchorTrendFlow 的平均 RMSE 高 7.05%，MAE 低 4.70%。共享参考库对整体结果有实质影响。AnchorTrendFlow 在此前开发中多次查看过 CS2_38，本次沿用其固定权重与十条独立轨迹的逐步中位数。PatchTST 使用确定性点预测。以上结果适用于该开发划分，不能当作独立盲测或跨数据集泛化结论。

## 代码来源和模型选择

从指定的本地 Time-Series-Library 提取 PatchTST 预测类，以及分块嵌入、全注意力和编码器。保留原 MIT 许可，省略其他任务及其独立依赖。使用原预测归一化、末端填充和展平输出头。对四种预测长度，用相同权重和随机种子在训练、推理两种模式核对本地原类与迁入代码的输出和参数梯度，逐值一致。

[迁入代码](../../../../src/anchortrendflow/models/patchtst.py) · [来源文件与哈希](source.json) · [一致性测试](../../../../tests/test_patchtst.py) · [验证选型](selection.json) · [各次最佳轮数](tables/selection.csv)

采用原库 MS 模式，将 HF1 至 HF8、SOH 依次排成九通道，按最后一列训练及评价 SOH。PatchTST 按通道独立编码，各通道共用网络参数。训练时批归一化统计量可受其他通道影响。推理时保持 SOH 不变而仅改变其他八个通道，SOH 输出不变，模型没有显式的跨通道融合。

| 配置 | 隐层宽度 | 注意力头 | 前馈维度 | 分块长度 / 步距 | 初始学习率 | 最多轮数 / 耐心值 | 验证 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| tslib | 512 | 8 | 2048 | 16 / 8 | 0.0001 | 10 / 3 | 0.7307 |
| compact | 32 | 4 | 128 | 16 / 8 | 0.001 | 100 / 15 | 0.7022 |
| short | 32 | 4 | 128 | 8 / 4 | 0.001 | 100 / 15 | 0.7250 |
| **medium** | **64** | **4** | **256** | **16 / 8** | **0.0005** | **100 / 15** | **0.6869** |

均采用两层编码器、GELU、0.1 dropout、Adam、批量 32 和标准化 SOH 的 MSE，保留最后不满一批的样本。tslib 使用库内 type1 学习率，其余使用余弦衰减。每次训练按验证 RMSE 保留最佳轮，四步长、三个种子等权选出统一配置。随机种子为 0、1、2。先完成 48 次 MS 训练并锁定配置，再按入选配置训练 12 次单通道对照。只对选中配置、默认配置和单通道配置进行测试。

## 复现

从项目根目录运行以下 PowerShell 命令。训练脚本会复用已完成的配置。仅重新汇总图表时运行第二条即可。

~~~powershell
.\.venv\Scripts\python.exe scripts/health_factors/baselines/run_patchtst.py
.\.venv\Scripts\python.exe scripts/health_factors/baselines/summarize_patchtst.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_patchtst.py -v
~~~

[训练和测试入口](../../../../scripts/health_factors/baselines/run_patchtst.py) · [汇总与画图](../../../../scripts/health_factors/baselines/summarize_patchtst.py) · [入选权重及逐窗口预测](runs/MS_medium/) · [单通道对照](runs/S_medium/) · [默认配置](runs/MS_tslib/)
