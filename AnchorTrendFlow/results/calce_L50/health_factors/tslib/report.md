# CALCE L50 五模型对比

[项目首页](../../../../README.md) · [主模型报告](../innovation_flow/report.md) · [对比表](tables/comparison.csv) · [三种子均值与标准差](tables/summary.csv) · [逐种子指标](tables/by_seed.csv) · [逐预测位置](tables/by_lead.csv) · [对比图 PDF](figures/comparison.pdf)

**结论**　共享训练库条件下，AnchorTrendFlow 的四步长 RMSE 和 MAE 均值全部最低。其平均 RMSE 为 0.53292，MAE 为 0.37540，相对平均表现最好的外部对照 iTransformer 分别降低 21.36% 和 30.35%。仅用各步长的完整训练窗口时，40 步由 TimeMixer 领先。

![两种训练数据范围下的 RMSE 与 MAE](figures/comparison.png)

所有数值均为测试电池 CS2_38 的 SOH 百分点，越低越好。每格为 **RMSE / MAE**。对同一个种子，将同一预测长度的全部窗口及未来位置一起计分。表中先平均种子 0、1、2，再等权平均四种长度。每列两项指标分别标出最低值。

## 完整训练窗口

各方法只使用当前预测长度的完整训练窗。AnchorTrendFlow 采用 `pyramid_local-strict`，只在本长度的完整训练窗中检索。PatchTST 使用原基线 `MS_medium`。

| 模型 | 10 步 | 20 步 | 30 步 | 40 步 | 等权均值 |
|---|---:|---:|---:|---:|---:|
| DLinear | 0.69265 / 0.52278 | 0.78097 / 0.60752 | 1.14600 / 0.91707 | 1.05520 / 0.84112 | 0.91870 / 0.72212 |
| iTransformer | 0.54470 / 0.39459 | 0.90202 / 0.73756 | 0.98618 / 0.79619 | 0.92531 / 0.79862 | 0.83955 / 0.68174 |
| TimeMixer | 0.57580 / 0.41219 | 0.91009 / 0.72896 | 1.01990 / 0.81322 | **0.87659** / **0.72649** | 0.84559 / 0.67022 |
| PatchTST | 0.60248 / 0.45083 | 0.82519 / 0.66099 | 0.97272 / 0.78337 | 0.87750 / 0.73359 | 0.81947 / 0.65719 |
| AnchorTrendFlow | **0.41002** / **0.26135** | **0.55870** / **0.39028** | **0.78600** / **0.57351** | 1.03606 / 0.77895 | **0.69770** / **0.50102** |

完整窗口下，三个新增模型中 iTransformer 的平均 RMSE 最低，TimeMixer 的平均 MAE 最低。TimeMixer 在 40 步的两项均值领先，RMSE 与 PatchTST 相差不足 0.001 个百分点。AnchorTrendFlow 严格参考库版本在 10、20、30 步领先，40 步落后于部分对照。

## 共享训练库

AnchorTrendFlow 采用当前主模型 `pyramid_local`。四个外部对照复用各自在完整训练窗口上选出的超参数，用同一份[共享训练库](../innovation_flow/banks/)重新训练。将 SOH 放在最后一列，只有有效目标位置参与每批 MSE 的计算。没有将完整训练窗再重复加入共享库。各方法仍只在原来的验证窗口和测试窗口计分。

| 模型 | 10 步 | 20 步 | 30 步 | 40 步 | 等权均值 |
|---|---:|---:|---:|---:|---:|
| DLinear | 0.67804 / 0.51437 | 0.73866 / 0.57884 | 0.74865 / 0.59328 | 0.83441 / 0.67703 | 0.74994 / 0.59088 |
| iTransformer | 0.46334 / 0.34444 | 0.63392 / 0.50127 | 0.84839 / 0.67959 | 0.76514 / 0.63049 | 0.67770 / 0.53895 |
| TimeMixer | 0.49987 / 0.37054 | 0.70874 / 0.54997 | 0.81195 / 0.62800 | 0.82030 / 0.64669 | 0.71022 / 0.54880 |
| PatchTST | 0.53267 / 0.41081 | 0.77352 / 0.61814 | 0.84089 / 0.66032 | 0.73689 / 0.61245 | 0.72099 / 0.57543 |
| AnchorTrendFlow | **0.37048** / **0.24459** | **0.45548** / **0.31451** | **0.59363** / **0.41246** | **0.71209** / **0.53006** | **0.53292** / **0.37540** |

在共享训练库下，只看四个外部对照，10、20 步由 iTransformer 领先，30 步由 DLinear 领先，40 步由 PatchTST 领先。按步长、指标和相同种子配对，新版 AnchorTrendFlow 对 DLinear 有 24/24 项更低，对 iTransformer、TimeMixer、PatchTST 分别有 23/24 项更低。共享库 TimeMixer 的 40 步 RMSE 在三个种子下为 1.01248、0.74259、0.70584，波动较大。

## 比较条件

[数据说明](../../../../data/calce_L50/README.md) · [训练对统计](../innovation_flow/tables/pool.csv) · [超参数与配置](../../../../scripts/health_factors/baselines/run_tslib.py) · [逐次验证记录](tables/selection.csv) · [配置排名](tables/validation.csv) · [验证锁](selection.json)

- 用 CS2_35、CS2_36 训练，在 CS2_37 验证。输入 50 个循环，使用项目既有标准化器。三个新增模型按 Time-Series-Library 的多变量输入、单目标预测方式使用 HF1–HF8 和 SOH，损失只取 SOH 通道。未传入未来特征或日历标记。各模型的跨通道能力由其原结构决定。
- 每个新增模型 4 组配置，每组 4 个步长、3 个种子，共 144 次训练。使用 Adam、批量 32、余弦学习率、最多 100 轮。每次保存验证 RMSE 最低的权重，连续 15 轮未改善即停。每个模型按验证 RMSE 等权均值锁定一套配置，平局按 MAE。锁定后评估 36 组权重。另训练及测试 36 组共享库对照，未在新数据范围重新搜索超参数。
- 复用以前保存的 AnchorTrendFlow 和 PatchTST 权重与预测，本轮没有重调这两种模型。AnchorTrendFlow 的严格参考库实验沿用主版选型。共享训练库匹配可用的参考起点及标签范围，AnchorTrendFlow 在训练和推理阶段使用检索，外部对照把这些有效标签直接用于训练。训练目标、参数量和推理开销各不相同。

| 入选模型 | 配置 | 验证 RMSE / MAE | 配置说明 |
|---|---|---:|---|
| [DLinear](runs/DLinear/avg7_0.005/) | `avg7_0.005` | 0.91880 / 0.75160 | 共享线性层，移动平均宽度 7，学习率 0.005。候选宽度 7、25，学习率 0.001、0.005 |
| [iTransformer](runs/iTransformer/medium/) | `medium` | 0.72184 / 0.57787 | 隐藏维 64、前馈维 256、4 头、2 层，学习率 0.0005。候选覆盖 32、64、128 维 |
| [TimeMixer](runs/TimeMixer/mixed_1/) | `mixed_1` | 0.72477 / 0.57091 | 混合通道，1 次二倍平均池化，隐藏维 16，前馈维 32，2 层，移动平均宽度 25，学习率 0.001。候选包含通道独立和混合模式及一、二次下采样 |

[四步长共有起点的结果](tables/macro.csv)在 `common_rmse` 和 `common_mae` 两列。各步长测试窗口分别有 225、127、71、26 个，共有 26 个起点。40 步测试窗口来自四份采集文件，窗口相互重叠，CS2_38 也曾用于多轮开发判断。不同随机种子只反映同一划分下的波动，均值差异不能直接解释为跨电池统计显著性。

## 实现和复核

模型来自指定的本地 Time-Series-Library，保留 [DLinear](../../../../src/anchortrendflow/models/tslib/DLinear.py)、[iTransformer](../../../../src/anchortrendflow/models/tslib/iTransformer.py)、[TimeMixer](../../../../src/anchortrendflow/models/tslib/TimeMixer.py) 的模型定义，依赖层只提取用到的类，导入改为包内相对路径。[MIT 许可](../../../../src/anchortrendflow/models/tslib/LICENSE) · [原文件与迁入文件摘要](source.json) · [一致性测试](../../../../tests/test_tslib.py)

[训练及选型](../../../../scripts/health_factors/baselines/run_tslib.py) · [指标复算](../../../../scripts/health_factors/baselines/summarize_tslib.py) · [绘图](../../../../scripts/health_factors/baselines/plot_tslib.py) · [核验记录](verification.json)

在已复用项目数据、原 PatchTST 和 AnchorTrendFlow 结果的环境中，从项目根目录运行。Linux 下将 `.\.venv\Scripts\python.exe` 换为已安装本项目的 `python`。本地原库路径改变时，可通过 `TSLIB_SOURCE` 设置一致性测试使用的原库路径。

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/health_factors/baselines/run_tslib.py --shared
.\.venv\Scripts\python.exe scripts/health_factors/baselines/summarize_tslib.py
.\.venv\Scripts\python.exe scripts/health_factors/baselines/plot_tslib.py
~~~

已有配置和校验一致的权重会复用。`--validation-only` 只训练并核对候选选型，默认运行不加 `--shared` 时只做完整窗口实验。汇总两种数据范围前需完成带 `--shared` 的命令。[完整窗口目录](runs/)和[共享训练库目录](shared/)均按模型、配置、步长和种子分组。各目录内的 `run.json` 包含训练曲线和最佳轮次，`model.pth` 为最佳权重，`val_predictions.npz`、`test_predictions.npz` 保存逐窗口预测、真实值、电池编号、预测起点及目标周期。

核对了 240 份验证与测试预测中的电池编号、起点、目标周期及真实值。重新加载 72 组新增模型权重，完成 144 次整批推理，重放预测与存档的最大绝对差为 0。迁入模型的前向输出和参数梯度与本地原库一致。
