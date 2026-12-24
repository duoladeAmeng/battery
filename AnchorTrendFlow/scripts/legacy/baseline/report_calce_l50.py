"""Render saved CALCE L50 metrics into a report and chart."""
from anchortrendflow.paths import DATA_L50, BASELINE
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = BASELINE
tables = out / "tables"
(out / "figures").mkdir(parents=True, exist_ok=True)
frame=pd.read_csv(tables/"metrics_by_seed.csv")
assert len(frame)==24
summary=frame.groupby(["split","H"]).agg(rmse=("rmse","mean"),rmse_std=("rmse","std"),
    mae=("mae","mean"),mae_std=("mae","std"),baseline=("persistence_rmse","mean"),
    windows=("windows","first")).reset_index()
summary.to_csv(tables/"summary.csv",index=False)
fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
for ax,split in zip(axes,["val","test"]):
    s=summary[summary.split==split]
    ax.errorbar(s.H,s.rmse,yerr=s.rmse_std,marker="o",capsize=4,label="AnchorTrendFlow")
    ax.plot(s.H,s.baseline,marker="s",linestyle="--",label="Persistence")
    ax.set(title="Validation" if split=="val" else "Test",xlabel="Forecast horizon (cycles)",ylabel="SOH RMSE (percentage points)",xticks=[10,20,30,40])
    ax.grid(alpha=.2)
    ax.legend()
fig.savefig(out/"figures/rmse_comparison.png",dpi=180)
plt.close(fig)
lines=["# CALCE 50 步输入实验","",
"完成四种预测长度及三个种子，共 12 次训练。每次 500 轮，每个窗口采样 10 条轨迹，使用 AnchorTrendFlow 的 multiscale_trend 编码器、delta 目标和 reference_transport 校正。批量大小 32，学习率 0.001，其余设置沿用训练入口默认值。","",
"## 数据与处理","",
"原始数据目录为 E:/CodeDir/BatteryDir/dataset/CALCE。复用项目已提取的 SOH 和 HF1–HF8，核验其引用的 104 个工作簿与指定目录文件的 SHA-256 一致。原目录另有两个工作簿未作为归档特征的直接来源。","",
"训练电池为 CS2_35、CS2_36，验证为 CS2_37，测试为 CS2_38。按同一电池的全局循环编号构建连续窗口，输入 50 步，步幅 1，允许跨采集段。每步代表一个记录循环，实际经过时间可变。","",
"沿用归档的因果历史修复，对仍然缺失的历史值，在同一电池内额外使用此前最多 3 个循环的可用值补齐。额外补值及来源循环保存在 additional_history_repairs.csv。预测标签保持归档的原始有效 SOH，锚点也须为有效实测值。未来出现无效标签的窗口被排除。","",
"标准化器仅在四种预测长度对应的训练历史循环去重后拟合，四组共用。参考库仅来自相应预测长度的训练窗口。","",
"| 预测长度 | 训练窗口 | 验证窗口 | 测试窗口 |","|---|---:|---:|---:|"]
counts=pd.read_csv(DATA_L50 / "processed/window_counts.csv",index_col=0)
for h in [10,20,30,40]:
    lines.append(f"| {h} | {counts.loc['train',str(h)]} | {counts.loc['val',str(h)]} | {counts.loc['test',str(h)]} |")
lines+=["","## 指标","","误差单位为 SOH 百分点，± 为三个随机种子之间的样本标准差。持久性基线将最后观测 SOH 用作所有未来步的预测。","",
"| 集合 | 预测长度 | RMSE | MAE | 基线 RMSE |","|---|---:|---:|---:|---:|"]
for r in summary.itertuples():
    lines.append(f"| {r.split} | {r.H} | {r.rmse:.4f} ± {r.rmse_std:.4f} | {r.mae:.4f} ± {r.mae_std:.4f} | {r.baseline:.4f} |")
lines+=["","![RMSE comparison](figures/rmse_comparison.png)","",
"10、20 步预测在测试集上的平均 RMSE 低于持久性基线，30、40 步高于基线。长预测组的训练窗口及参考库更小，这与误差变化同时发生，当前实验无法分离预测长度与样本组成的影响。测试仅含一块电池，重叠窗口具有相关性，三个种子的标准差仅反映该划分下训练和采样波动。新窗口协议、历史长度和步幅与既有实验不同，指标不构成只改变输入长度的受控对比。","",
"## 留痕与复用","",
"- [处理数据](../../../../data/calce_L50/processed/) 包含协议、处理后的特征、原始标签、窗口索引、源文件清单、拒绝原因及新增补值记录。",
"- [标准化记录](../../../../data/calce_L50/preprocessing/) 包含标准化器及其拟合循环。",
"- [审计记录](../../../../data/calce_L50/audit/) 包含原始工作簿核验和旧同段规则的窗口审计。",
"- [runs](runs/) 下各运行保存模型、参考库、完整配置、500 轮损失及验证和测试的 10 条采样轨迹。",
"- [逐种子指标](tables/metrics_by_seed.csv)、[汇总表](tables/summary.csv)和[复核记录](verification.json)。","",
"在项目目录运行以下命令可复核或复用。实验脚本会跳过已存在完整 run.json 的运行。","",
"~~~powershell",
".\\.venv\\Scripts\\python.exe scripts/legacy/baseline/run_calce_l50.py",
".\\.venv\\Scripts\\python.exe scripts/legacy/baseline/run_calce_l50.py --summarize",
".\\.venv\\Scripts\\python.exe scripts/legacy/baseline/report_calce_l50.py",
"~~~",""]
(out/"report.md").write_text("\n".join(lines),encoding="utf-8")
