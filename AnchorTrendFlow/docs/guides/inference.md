# 使用已训练的 AnchorTrendFlow 预测 SOH

[项目首页](../../README.md) · [环境与复现](health_factors.md) · [当前模型报告](../../results/calce_L50/health_factors/innovation_flow/report.md)

## 容量矩阵版

在 AnchorTrendFlow 项目根目录执行以下命令。提供同一块电池按时间从早到晚排列的原始 CALCE CS2 工作簿。例子使用 CS2_38 的第 331 至 380 个循环作为历史，预测第 381 至 420 个循环。程序从原始记录计算容量矩阵与 SOH，全程无需准备 HF1–HF8。

~~~powershell
.\.venv\Scripts\python.exe scripts/paired_capacity/predict.py ../../dataset/CALCE/CS2_38/CS2_38_10_14_10.xlsx ../../dataset/CALCE/CS2_38/CS2_38_10_21_10.xlsx --csv results/calce_L50/paired_capacity/example_forecast.csv
~~~

默认加载 [充放电矩阵版 40 步、种子 0](../../results/calce_L50/paired_capacity/selected/H40_seed0/)。用 `--run results/calce_L50/paired_capacity/selected/H20_seed0` 可改为预测 20 步。程序优先使用 CUDA，也可指定 `--device cpu`。CSV 中的 lead 为相对预测步长，其余列为 10 条样本的第 10、50、90 百分位，单位为 SOH 百分数。[示例输出](../../results/calce_L50/paired_capacity/example_forecast.csv)为 CUDA 结果。CPU 与 CUDA 的随机数序列不同，逐点结果会有差异。分位数反映样本离散程度，区间尚未校准。

**输入要求**　适用于与训练条件相同的 1.1 Ah CS2 电池。工作簿应有一个 Channel_ 工作表，包含 Cycle_Index、Step_Index、Date_Time、Current(A)、Voltage(V)、Charge_Capacity(Ah)、Discharge_Capacity(Ah)。程序读取恒流充电阶段 2、恒压充电阶段 4 和约 1.1 A 放电阶段 7。每份工作簿的首个循环按原协议视为初始状态不确定。历史质量不合格的位置最多向前查找 3 个循环，最后一个循环必须实测有效。建议多提供一份前序工作簿，以覆盖窗口开头的缺测。文件应来自同一块电池，且不缺整段记录。

已有曲线时可直接调用 [predict_capacity](../../src/anchortrendflow/experiments/capacity.py)，也可用 [read_history](../../src/anchortrendflow/data/capacity.py) 读取工作簿。充放电版输入形状为 B × 50 × 200，依次拼接放电 Q(V) 的 100 点、恒流充电 Q(V) 的 50 点和恒压充电 Q(I) 的 50 点，均为相对各自阶段开始前的累计容量。第二个数组是每个循环结束时的完整放电量，形状为 B × 50，单位均为 Ah。[各阶段网格定义](../../results/calce_L50/paired_capacity/report.md#输入与检索)。不要事先减去基准曲线或自行标准化。

~~~python
import numpy as np
from anchortrendflow.data.capacity import read_history
from anchortrendflow.experiments.capacity import PAIRED_OUT, predict_capacity

curves, totals = read_history(["../../dataset/CALCE/CS2_38/CS2_38_10_14_10.xlsx",
                              "../../dataset/CALCE/CS2_38/CS2_38_10_21_10.xlsx"], paired=True)
paths = predict_capacity(PAIRED_OUT / "selected/H40_seed0", curves, totals)
median_percent = np.median(paths, axis=0) * 100
~~~

**兼容初版**　仅有放电容量列时，可用 `--run results/calce_L50/legacy/capacity_flow/selected/H40_seed0` 载入[初版放电矩阵模型](../../results/calce_L50/legacy/capacity_flow/report.md)。Python 中把 paired 改为 False，并用 OUT 替换 PAIRED_OUT。此时只传 B × 50 × 100 的放电容量矩阵及完整放电量。两个版本迁移时均需保留所选目录内的 model.pth、run.json 和上一级目录的 bank.npz。推理接口面向训练库以外的电池。训练电池回测须排除自身参考。下文的九通道示例仅适用于原健康因子版。

## 多模型同时预测

从同一组原始工作簿计算一次充放电历史。下面的命令输出 DLinear、iTransformer、TimeMixer、PatchTST、AnchorTrendFlow、掩码版和两种融合对照的逐步预测，单位为 SOH 百分数。

~~~powershell
.\.venv\Scripts\python.exe scripts/paired_baselines/predict.py ../../dataset/CALCE/CS2_38/CS2_38_10_14_10.xlsx ../../dataset/CALCE/CS2_38/CS2_38_10_21_10.xlsx --pool shared --horizon 40 --seed 0 --mix --csv results/calce_L50/paired_baselines/example_forecast.csv
~~~

使用 `--pool complete` 可切换至完整训练窗口，掩码版只在共享库下可用。省略 `--mix` 会跳过两种附加融合对照。可选长度为 10、20、30、40，种子为 0、1、2。主模型两版输出按 10 条采样轨迹逐位置取中位数。外部对照直接输出点预测。[示例 CSV](../../results/calce_L50/paired_baselines/example_forecast.csv) 采用共享库、40 步、种子 0 和 CUDA。历史中 1 行使用前次有效测量。示例供检查推理接口，正式评估见[同窗口对比报告](../../results/calce_L50/paired_baselines/report.md)。

## 选择权重

[主模型目录](../../results/calce_L50/health_factors/innovation_flow/runs/pyramid_local/)按 `H{预测长度}_seed{随机种子}` 命名。长度可选 10、20、30、40，种子可选 0、1、2。以下示例使用 [H40_seed0](../../results/calce_L50/health_factors/innovation_flow/runs/pyramid_local/H40_seed0/)。

[推理函数 predict_history](../../src/anchortrendflow/experiments/lead_memory.py)从单次运行目录读取 `run.json` 和 `model.pth`，按配置定位[同一实验下的训练参考库](../../results/calce_L50/health_factors/innovation_flow/banks/)和[标准化器](../../data/calce_L50/preprocessing/normalizer.joblib)。迁移时保留相对目录。单独复制权重文件会缺少配置和参考数据。

使用[掩码监督权重](../../results/calce_L50/health_factors/masked_flow/runs/sparse_prior/)时，把下方 root 改成 `Path("results/calce_L50/health_factors/masked_flow")`，folder 改成 `root / "runs/sparse_prior/H40_seed0"`。推理时无需传入未来标签或掩码。

## 跑通一个窗口

从项目根目录在 PowerShell 执行以下整段命令。示例按测试集索引定位一个已知窗口，送入模型的只有起点及之前的 50 个循环，运行过程不写入实验目录。

~~~powershell
@"
from pathlib import Path

import numpy as np
import pandas as pd

from anchortrendflow.experiments.lead_memory import predict_history

root = Path("results/calce_L50/health_factors/innovation_flow")
folder = root / "runs/pyramid_local/H40_seed0"
data = Path("data/calce_L50/processed")
idx = pd.read_csv(data / "window_index.csv")
row = idx.query("split == 'test' and H == 40").iloc[0]
features = pd.read_csv(data / "cleaned_cycle_features.csv")
cell = features[features.battery_id == row.battery_id].set_index("cycle")
cols = ["SOH"] + [f"HF{i}" for i in range(1, 9)]
cycles = range(int(row.origin_cycle) - 49, int(row.origin_cycle) + 1)
history = cell.loc[cycles, cols].to_numpy()[None, :, :]

paths = predict_history(folder, history)
assert paths.shape == (10, 1, 40) and np.isfinite(paths).all()
prediction = np.median(paths, axis=0)
print(row.sample_id, paths.shape, prediction.shape)
print(np.round(prediction[0, :5] * 100, 4))
"@ | .\.venv\Scripts\python.exe -
~~~

在本机环境中，窗口为 `CS2_38_L50_H40_O0282`，轨迹形状为 `(10, 1, 40)`，取中位数后的形状为 `(1, 40)`。打印的前五步 SOH 以百分数表示。

## 换成新电池

将示例中从 `data = ...` 到 `history = ...` 的数据读取代码替换为自己的历史数组。保持以下约定。

| 项目 | 要求 |
|---|---|
| 数组形状 | `B × 50 × 9`，B 为窗口数。每个窗口只包含同一电池的历史，按时间从早到晚排序 |
| 通道次序 | `SOH, HF1, HF2, HF3, HF4, HF5, HF6, HF7, HF8`，特征定义及单位与训练时一致 |
| 数值 | 输入未标准化的有限值。SOH 为小数，例如 90% 传入 0.90。函数会在内部标准化 |
| 返回值 | `10 × B × H` 的 SOH 小数轨迹。按第 0 维取中位数得到 `B × H` 点预测，显示百分数时乘以 100 |
| 适用范围 | 面向未进入训练库的电池。训练集评估需排除自身参考，请使用正式评估脚本 |

切换步长时同步调整训练目录、示例的 `H` 筛选条件和形状断言。单窗口与完整批次分配到的随机噪声可能不同，不能直接逐值对比两次采样。重放论文结果请使用[整批复核命令](health_factors.md#复核现有结果)。
