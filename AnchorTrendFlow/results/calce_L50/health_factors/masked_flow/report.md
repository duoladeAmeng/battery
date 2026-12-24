# AnchorTrendFlow 的不完整目标掩码监督

[项目首页](../../../../README.md) · [五模型统一监督对比](tables/shared_comparison.csv) · [逐长度对照](tables/comparison.csv) · [逐种子结果](tables/by_seed.csv) · [权重](runs/sparse_prior/) · [核验记录](verification.json) · [矢量图](figures/masked_supervision.pdf)

**结论**　掩码监督使 AnchorTrendFlow 能使用共享库中所有有效的训练目标。验证集选出的 `sparse_prior` 在测试电池 CS2_38 上优于四个外部对照的全部步长均值。与原版 `pyramid_local` 相比，其 RMSE、MAE 分别升高 0.41%、0.53%，CRPS 降低 0.62%。因此保留原版点预测结果，将本轮作为统一训练目标范围的独立对照。数据利用范围扩大，尚无点精度改善证据。

![40 步有效目标数量及各长度误差降幅](figures/masked_supervision.png)

左图统计每个预测位置可用的真实标签数。右图为掩码版相对原版的误差降幅，正值表示改善。

## 对照设计

保留多尺度历史编码器、参考注意力、四层 DiT、27,441 个可训练参数，以及 50 步 SOH 与 HF1–HF8 输入。CS2_35、CS2_36 用于训练，CS2_37 用于验证，CS2_38 用于测试。训练时检索只允许来自另一块训练电池的参考。所有版本的验证、测试起点和真实目标一一对应。各步长均使用完整的测试目标。

| 输出步数 | 完整训练窗 | 新训练起点 | 其中部分标签起点 | 每轮有效目标数 | 原版 / 新版更新次数 |
|---:|---:|---:|---:|---:|---:|
| 10 | 601 | 982 | 381 | 8,155 | 1,900 / 3,100 |
| 20 | 297 | 989 | 692 | 14,163 | 1,000 / 3,100 |
| 30 | 142 | 989 | 847 | 18,410 | 500 / 3,100 |
| 40 | 54 | 989 | 935 | 20,864 | 200 / 3,100 |

每个起点必须有完整的输入、真实锚点和至少一个有效未来目标。标签只来自四种长度原始训练标签的并集，相应起点与该目标属于同一采集段。掩码允许中间缺测。40 步任务中第 1 步有 916 个标签，第 40 步有 158 个标签，全部 40 步都有效的只有 54 个起点。各位置存在重叠测量。[逐位置统计](tables/support.csv) · [训练库实现](../../../../src/anchortrendflow/data/lead_bank.py)

- **previous** 复用[原版](../innovation_flow/report.md)的完整窗口监督和共享库检索。
- **masked** 直接用共享库起点训练，每批给所有有效位置相同的基本权重。
- **balanced** 用训练集中各位置的有效标签数倒数加权，减少近端高频目标在损失中的占比。
- **sparse_prior** 保持有效位置等权，依据各位置有效标签数调整原有参考中心约束。该方案是在检查前两种方案的验证结果后增加的，三种方案都在本轮测试前完成训练和选型。
- **steps_control** 只重复打乱完整训练窗，保持原版训练目标、参考库和尺度估计，每轮抽取与掩码版相同数量的窗口，使优化器步数和末批大小一致。此对照不参与掩码方案选型。

各新增方案均用 100 轮 AdamW，批量 32，初始学习率 0.001，沿用预热和余弦衰减。按验证集四步长、三个种子等权的 RMSE 在三种掩码方案中选定统一配置，平局比较 MAE。[选型记录](selection.json)保存数据、配置、权重与验证预测摘要。[全部验证结果](tables/validation.csv)

## 实现

[训练入口](../../../../scripts/health_factors/model/run_masked_flow.py) · [训练数据与尺度](../../../../src/anchortrendflow/experiments/lead_memory.py) · [流匹配损失](../../../../src/anchortrendflow/flow_matching.py) · [DiT 注意力](../../../../src/anchortrendflow/models/dit.py)

令 $M_{ik}$ 为训练样本 $i$ 在预测位置 $k$ 的有效标记，$y_{ik}$ 为相对当前 SOH 的标准化位移，$z$ 为初始噪声。插值前用条件选择将缺失位置的终点设为相同的起始噪声，防止占位值或 NaN 进入路径。有效位置用 $x_t=(1-t)z+ty$，速度目标为 $y-z$。缺失位置沿路径保持静止。每层自注意力都禁止读取缺失位置的键和值，历史前缀始终可见。

令 $n_k=\sum_i M_{ik}$，按整个训练集的有效位置计算 $s_k^2=\sum_{i:M_{ik}=1}y_{ik}^2/n_k$，沿用原版的尺度下限。有效位置上的速度误差和终点残差共同参与训练。记 $r_{ik}$ 为预测终点相对参考中心的残差，批次损失为

$$
\mathcal L=\frac{H}{50+H}
\frac{\sum_{i,k:M_{ik}=1}w_k\left[(v_{\theta,ik}-(y_{ik}-z_{ik}))^2+
\lambda_k r_{ik}^2/s_k^2\right]}{\sum_{i,k:M_{ik}=1}w_k}.
$$

固定因子保留完整标签时的原损失量级。简单掩码版取 $w_k=\lambda_k=1$。平衡版取 $w_k=\bar n/n_k$、$\lambda_k=1$。入选版取 $w_k=1$、$\lambda_k=\max_j n_j/n_k$。例如 40 步任务最后一个位置的参考约束系数约为首步的 5.8 倍。所有惩罚都只作用于已观测目标。验证、测试和新电池推理不提供未来掩码，模型一次生成所有未来位置。

## 验证与测试

主指标沿用每次 10 条独立高斯初值的 Dopri5 轨迹，逐位置取中位数。每个种子先在所有窗口及位置计算误差，再平均三个种子、四个长度。RMSE、MAE、CRPS 和区间宽度均为 SOH 百分点。CRPS 由十条样本的经验分布计算，越低越好。

| 方案 | 验证 RMSE | 测试 RMSE | 测试 MAE | 测试 CRPS | 名义 80% 覆盖率 | 平均区间宽度 |
|---|---:|---:|---:|---:|---:|---:|
| 原版 previous | 0.35351 | 0.53292 | 0.37540 | 0.29762 | 54.48% | 0.67603 |
| 简单掩码 masked | 0.35377 | 0.53579 | 0.37780 | 0.29619 | 55.71% | 0.71088 |
| 位置平衡 balanced | 0.35061 | 0.53643 | 0.37865 | 0.29810 | 55.41% | 0.70791 |
| 入选掩码 sparse_prior | 0.35020 | 0.53513 | 0.37739 | 0.29576 | 55.51% | 0.69927 |
| 等更新次数 steps_control | 0.34284 | 0.53127 | 0.37378 | 0.30225 | 48.64% | 0.57880 |

| 预测长度 | 原版 RMSE / MAE | 入选掩码 RMSE / MAE | 等更新次数 RMSE / MAE |
|---:|---:|---:|---:|
| 10 | 0.37048 / 0.24459 | 0.37055 / 0.24460 | 0.37072 / 0.24454 |
| 20 | 0.45548 / 0.31451 | 0.45653 / 0.31515 | 0.45553 / 0.31398 |
| 30 | 0.59363 / 0.41246 | 0.59688 / 0.41596 | 0.59299 / 0.41177 |
| 40 | 0.71209 / 0.53006 | 0.71656 / 0.53386 | 0.70584 / 0.52485 |

[均值及种子间标准差](tables/summary.csv) · [宏平均](tables/macro.csv) · [逐位置误差](tables/by_lead.csv)

同等更新次数下，完整窗口对照的平均 RMSE、MAE 更低，掩码版的 CRPS 和覆盖率更好。掩码版的区间略宽，仍明显低于名义覆盖率。加入更多监督位置时，各步位移尺度也重新估计，因此不能把全部变化单独归因于掩码。

## 统一监督范围下的外部对照

逐一比对 [DLinear、iTransformer、TimeMixer 和 PatchTST](../tslib/report.md) 的共享库文件摘要、训练起点数和有效目标数。四组对照直接复用之前保存的共享库测试结果。所有模型均使用相同训练起点和有效标签，网络结构、损失函数、训练预算及推理阶段的检索开销各异。

| 方法 | 平均 RMSE | 平均 MAE | 掩码版在相同种子和步长下胜出项数 |
|---|---:|---:|---:|
| AnchorTrendFlow 掩码版 | 0.53513 | 0.37739 | — |
| iTransformer | 0.67770 | 0.53895 | 22 / 24 |
| TimeMixer | 0.71022 | 0.54880 | 23 / 24 |
| PatchTST | 0.72099 | 0.57543 | 23 / 24 |
| DLinear | 0.74994 | 0.59088 | 24 / 24 |

掩码版在每种长度的两项均值上均领先四个外部对照。相对平均误差最低的外部对照 iTransformer，平均 RMSE 与 MAE 分别低 21.04% 和 29.98%。请使用[本轮统一监督表](tables/shared_comparison.csv)，旧版五模型表中的 AnchorTrendFlow 仍使用完整训练窗监督。

## 稳健性与边界

- [重放检查](tables/replay.csv)用 50 步原始历史重建 48 组新权重及 12 组旧权重的验证和测试轨迹，120 批结果最大绝对差为 0。单元测试覆盖缺失值替换、有效位置梯度隔离、全有效时损失一致、按位置统计尺度及 CUDA 图中掩码更新。
- 固定权重，另外生成 100 条轨迹，每组 10 条，共 10 次重复。相同步长和种子在不同模型间共享初值。10 次中，入选掩码版的 RMSE、MAE 均高于原版，CRPS 均低于原版。重复平均的 RMSE / MAE / CRPS 为掩码版 0.53539 / 0.37685 / 0.29557，原版 0.53327 / 0.37478 / 0.29745。[配对采样明细](tables/sampling_by_seed.csv) · [逐组汇总](tables/sampling_repeats.csv)
- 这些重复只检查采样噪声。CS2_38 曾参与多轮开发，40 步仅有 26 个重叠窗口。没有独立电池上的统计显著性证据。新增掩码模型保存在独立目录，原版未替换。

## 复现与推理

在含 [CALCE L50 数据](../../../../data/calce_L50/README.md)、[原模型](../innovation_flow/report.md)和[五模型对照](../tslib/report.md)的项目根目录使用 CUDA 环境。带掩码的自注意力使用本机已验证的 timm 1.0.30。以下 PowerShell 命令可按顺序复用或补齐实验。Linux 可将解释器路径改为已安装本项目的 python。

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/health_factors/model/run_masked_flow.py
.\.venv\Scripts\python.exe scripts/health_factors/model/evaluate_masked_flow.py --test
.\.venv\Scripts\python.exe scripts/health_factors/model/summarize_masked_flow.py
.\.venv\Scripts\python.exe scripts/health_factors/model/plot_masked_flow.py
.\.venv\Scripts\python.exe scripts/health_factors/model/check_masked_sampling.py
~~~

去掉 `--test` 只生成或复核选型记录。最后一条命令用于额外的采样诊断。新电池推理参照[推理指南](../../../../docs/guides/inference.md)，使用 [H40_seed0](runs/sparse_prior/H40_seed0/) 等训练目录，保留[同轮参考库](banks/)及数据目录中的标准化器。
