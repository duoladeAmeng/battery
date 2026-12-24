# AnchorTrendFlow

利用最近 **50 个循环**的 SOH 和 HF1–HF8，预测未来 **10、20、30、40 个循环**的 SOH 轨迹。当前论文实验使用 CALCE 数据集，选用 `innovation_flow / pyramid_local`。

**直接输入 CALCE 工作簿**　[充放电容量矩阵版](results/calce_L50/paired_capacity/report.md)自动读取充电、放电容量曲线和历史 SOH，无需 HF1–HF8。CS2_38 上，四种步长的平均 RMSE / MAE 从健康因子版的 0.53292 / 0.37540 降到 **0.44497 / 0.31892**。改进同时包含输入和参考检索设置。下方论文实验保留原版结果。

[Excel 推理示例](docs/guides/inference.md#容量矩阵版) · [充放电权重](results/calce_L50/paired_capacity/selected/) · [对比图](results/calce_L50/paired_capacity/comparison.png) · [初版放电矩阵](results/calce_L50/capacity_flow/report.md)

**统一容量矩阵对照**　DLinear、iTransformer、TimeMixer、PatchTST 和 AnchorTrendFlow 均使用相同的 50 × 201 历史输入，分别在完整窗口和共享训练库上重训。[对照报告](results/calce_L50/paired_baselines/report.md) · [逐步长对比](results/calce_L50/paired_baselines/tables/comparison.csv) · [同一工作簿的多模型预测](docs/guides/inference.md#多模型同时预测)

[当前实验报告](results/calce_L50/innovation_flow/report.md) · [复现实验](docs/guides/reproduce.md) · [用权重推理](docs/guides/inference.md) · [数据处理记录](data/calce_L50/README.md) · [结果与文件说明](results/calce_L50/README.md) · [历史实验](docs/experiments/README.md)

[五模型对比报告](results/calce_L50/tslib/report.md) · [完整窗口及共享训练库对比表](results/calce_L50/tslib/tables/comparison.csv) · [五模型对比图](results/calce_L50/tslib/figures/comparison.pdf)

[新增掩码监督实验](results/calce_L50/masked_flow/report.md) · [统一监督范围下的五模型比较](results/calce_L50/masked_flow/tables/shared_comparison.csv) · [训练与推理入口](scripts/README.md#不完整目标的掩码监督)

掩码版允许每个训练窗口只提供部分未来 SOH 标签。它使用与四组外部对照相同的有效训练位置。在 CS2_38 上，掩码版的点预测误差略高于原主模型，概率评分略有改善。下方主结果继续对应原版 pyramid_local。

## 当前结果

模型保留多尺度趋势编码器和四层 DiT。参考注意力根据历史波动调整参考轨迹的位移，速度场根据预测跨度使用相应的历史差分尺度。两项改动在模型内部生效，输出沿用独立采样的逐位置中位数。

| 模型 | 平均 RMSE ↓ | 平均 MAE ↓ | 40 步 RMSE ↓ | 40 步 MAE ↓ |
|---|---:|---:|---:|---:|
| **AnchorTrendFlow · pyramid_local** | **0.5329** | **0.3754** | **0.7121** | **0.5301** |
| AnchorTrendFlow · relative@100 | 0.6848 | 0.4616 | 0.9124 | 0.6260 |
| PatchTST · medium | 0.8195 | 0.6572 | 0.8775 | 0.7336 |
| PatchTST · medium，共享训练库 | 0.7210 | 0.5754 | 0.7369 | 0.6124 |

数值为 CS2_38 上的 SOH 百分点。每个预测长度先对三个种子的指标取均值，再对四种长度等权平均。[逐步长比较](results/calce_L50/innovation_flow/tables/comparison.csv) · [组件消融](results/calce_L50/innovation_flow/tables/macro.csv) · [论文图 PDF](results/calce_L50/innovation_flow/figures/comparison.pdf)

**结论范围**　新版在四个步长的 RMSE、MAE 均值上均优于两组 PatchTST。限制参考库仅使用同长度完整训练窗时，40 步仍落后。CS2_38 已参与多轮开发，40 步只有 26 个重叠窗口。名义 80% 区间的实测覆盖率为 54.48%。详见[消融与局限](results/calce_L50/innovation_flow/report.md#组件贡献与局限)。

## 项目目录

~~~text
AnchorTrendFlow/
├── src/anchortrendflow/
│   ├── models/              AnchorTrendFlow、PatchTST 和 tslib 对照模型
│   ├── data/                数据加载、窗口构建和训练参考库
│   └── experiments/         多版共用的训练、采样与推理函数
├── scripts/
│   ├── data/                工作簿核验和 L50 数据准备
│   ├── paper/               当前主模型的训练、评估、汇总、制图
│   ├── baseline/            PatchTST、DLinear、iTransformer、TimeMixer
│   ├── legacy/              上版模型、DiT 消融、早期基线和 L16 脚本
│   └── train_calce.py       通用单次训练入口
├── data/
│   ├── calce_L50/           当前窗口、标签、标准化器与来源记录
│   └── calce_L16/           早期窗口及 L50 复用的周期级特征
├── results/
│   ├── calce_L50/
│   │   ├── masked_flow/     掩码监督、等更新次数对照与重放结果
│   │   ├── innovation_flow/ 当前模型、参考库、消融和共享库 PatchTST
│   │   ├── tslib/           三个新增对照模型和五模型对比表
│   │   ├── patchtst/        原 PatchTST 基线
│   │   ├── lead_memory/     上版 relative@100
│   │   ├── dit_ablation/    早期 DiT 消融
│   │   └── baseline/        最初的 L50 实验
│   └── calce_L16/           早期实验结果
├── docs/                    guides 操作指南、experiments 历史实验
├── tests/                   模型、推理和原库一致性测试
└── archive/                 独立探索和停用脚本
~~~

[脚本与旧路径对照](scripts/README.md) · [实验结果索引](results/calce_L50/README.md) · [历史实验复现](docs/experiments/README.md)

## 常用入口

| 任务 | 文件或目录 |
|---|---|
| 查看模型实现 | [历史编码与速度场](src/anchortrendflow/models/dit.py) · [参考注意力](src/anchortrendflow/models/lead_memory.py) · [训练参考库](src/anchortrendflow/data/lead_bank.py) |
| 查看训练和采样 | [流匹配损失](src/anchortrendflow/flow_matching.py) · [采样](src/anchortrendflow/sampling.py) · [训练和推理公共实现](src/anchortrendflow/experiments/lead_memory.py) |
| 运行当前实验 | [脚本索引](scripts/README.md) · [候选训练](scripts/paper/run_innovation_flow.py) · [选型与评估](scripts/paper/evaluate_innovation_flow.py) |
| 核查结果 | [选型记录](results/calce_L50/innovation_flow/selection.json) · [逐种子指标](results/calce_L50/innovation_flow/tables/by_seed.csv) · [复核记录](results/calce_L50/innovation_flow/verification.json) |
| 加载模型 | [12 组入选权重](results/calce_L50/innovation_flow/runs/pyramid_local/) · [训练参考库](results/calce_L50/innovation_flow/banks/) · [标准化器](data/calce_L50/preprocessing/normalizer.joblib) |

在项目根目录的 PowerShell 中运行 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` 可检查现有代码。训练和推理使用 CUDA。重新生成比较表和图形请按[复现指南](docs/guides/reproduce.md)操作。
