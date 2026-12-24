# 复现 CALCE L50 主实验

[项目首页](../../README.md) · [脚本索引](../../scripts/README.md) · [数据处理](../../data/calce_L50/README.md) · [输出说明](../../results/calce_L50/README.md) · [推理示例](inference.md)

所有命令在含 `pyproject.toml` 的 AnchorTrendFlow 根目录通过 PowerShell 执行。已有完整实验文件时，直接进行下节的结果复核即可。

## 复核现有结果

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/health_factors/model/summarize_innovation_flow.py
.\.venv\Scripts\python.exe scripts/health_factors/model/plot_innovation_flow.py
~~~

第一条检查模型与推理逻辑。第二条读取已保存的候选训练、消融和对照结果，核对数据与权重摘要，使用 CUDA 重放入选模型，更新[统计表](../../results/calce_L50/health_factors/innovation_flow/tables/)和[核验记录](../../results/calce_L50/health_factors/innovation_flow/verification.json)。第三条从 `summary.csv` 更新[图形](../../results/calce_L50/health_factors/innovation_flow/figures/)。这些命令不更新训练权重，文字报告单独维护。

本轮核验值为 `selected = pyramid_local`，`trained = 120`，`tested = 60`，`patchtst_shared_runs = 12`。12 组权重分别重放验证和测试两批历史，`max_replay_error` 共 24 项，当前均为 0。`matches_per_seed` 和 `wins_vs_patchtst_shared` 分别记录相对原 PatchTST 和共享库 PatchTST 的逐种子胜出次数。

## 环境与依赖

本机使用 Python 3.12.13、PyTorch 2.14.1+cu130、torchvision 0.29.1+cu130。新环境使用 Python 3.12 或更高版本，先安装与本机 CUDA 兼容且版本匹配的 torch 和 torchvision，再在该环境执行 `python -m pip install -e .`。参见[包配置](../../pyproject.toml)和[本机依赖版本](../../requirements.txt)。

~~~powershell
.\.venv\Scripts\python.exe -c "import torch, anchortrendflow; print(torch.__version__, torch.cuda.is_available())"
~~~

当前训练、采样和整批重放需要 CUDA。PatchTST 的原库一致性测试默认读取[来源记录](../../results/calce_L50/health_factors/patchtst/source.json)中的本地目录。若原库位置不同，设置 `$env:PATCHTST_SOURCE` 指向匹配该记录的 Time-Series-Library 根目录。原库缺失时对应测试会跳过，已迁入的[模型代码](../../src/anchortrendflow/models/patchtst.py)仍可用于训练。

## 准备数据与固定对照

已有数据及基线时跳过此节。若从现有周期特征重新构建，先保留 [L16 周期特征和标签](../../data/calce_L16/processed/)，再执行以下两条命令。核验会更新 `audit/`。当目标目录已有 `processed/protocol.json` 时，准备脚本直接复用现有数据。可传入 `--output` 指定另一个目录做独立核对，正式训练默认仍读取 `data/calce_L50/`。

~~~powershell
.\.venv\Scripts\python.exe scripts/data/audit_calce_l50.py "E:\CodeDir\BatteryDir\dataset\CALCE"
.\.venv\Scripts\python.exe scripts/data/prepare_calce_l50.py
~~~

当前比较依赖两组已保存的对照。若确实缺失，依次完成以下步骤。

1. 按[上一版训练与评估流程](../../results/calce_L50/legacy/lead_memory/report.md#复现与复核)恢复 `lead_memory`，包括 `selection_field.json`、参考库、`relative@100` 及严格参考库消融的权重与预测。
2. 保留 [PatchTST 来源记录](../../results/calce_L50/health_factors/patchtst/source.json)，执行[原 PatchTST 复现流程](../../results/calce_L50/health_factors/patchtst/report.md#复现)，生成 `selection.json`、主对照、单通道与默认配置预测，以及 `tables/summary.csv`。此处汇总脚本依赖上一步的结果。

## 补齐或重跑当前实验

~~~powershell
.\.venv\Scripts\python.exe scripts/health_factors/model/run_innovation_flow.py
.\.venv\Scripts\python.exe scripts/health_factors/model/evaluate_innovation_flow.py --controls --test
.\.venv\Scripts\python.exe scripts/health_factors/baselines/run_patchtst_shared.py
~~~

1. 训练六组候选。只做小范围训练可改用 `run_innovation_flow.py --names pyramid_local --seeds 0`，覆盖四个步长。正式选型需要全部候选和三个种子的记录。
2. 在 CS2_37 上按四种长度和三个种子等权的 RMSE 选型，平局比较 MAE。只执行 `evaluate_innovation_flow.py` 可生成或核对选型记录。带上 `--controls --test` 后补充消融训练，再评估入选模型和消融。
3. 共享训练库 PatchTST 读取当前实验的 `banks/shared_H*.pth` 和原 PatchTST 的入选配置，写入独立的 `patchtst_shared/`。完成后回到[复核现有结果](#复核现有结果)。

原有配置匹配时脚本复用已完成记录。要独立重训，在项目副本中保留上游数据及两组固定对照，为 `results/calce_L50/health_factors/innovation_flow/` 使用空输出目录。若验证锁与数据或权重摘要不匹配，应先检查数据版本和配套文件，避免把不同轮次的结果混在一起。
