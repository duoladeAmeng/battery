"""Render aggregate and matched-origin CALCE DiT results from the verified tables."""
import json
from anchortrendflow.paths import PAPER
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLES = PAPER / "tables"
FIGURES = PAPER / "figures"
LABELS = {
    "base": "原版",
    "history_attention": "历史交叉注意力",
    "scale": "速度场尺度分解",
    "anchor": "锚点损失",
    "both": "尺度分解与锚点损失",
    "support": "尺度分解与样本量自适应锚点损失",
    "support_loss": "仅样本量自适应锚点损失（事后对照）",
}
HORIZONS = (10, 20, 30, 40)


def figure(table, chosen):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.85), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, top=.87, bottom=.26, wspace=.1)
    for ax, split, title in zip(axes, ["val", "test"], ["Validation  /  CS2_37", "Test  /  CS2_38"]):
        group = table.loc[split]
        for method, color, marker, label in [
            ("base", "#395476", "o", "AnchorTrendFlow"),
            (chosen, "#bc4821", "s", "Validation-selected variant"),
        ]:
            block = group.loc[method].sort_index()
            ax.errorbar(block.index, block.rmse, yerr=block.rmse_sd, capsize=3,
                        color=color, marker=marker, linewidth=1.8, label=label)
        ax.plot(HORIZONS, group.loc["base"].sort_index().persistence_rmse, color="#626a70",
                marker="^", markersize=4, linestyle="--", linewidth=1.3, label="Persistence")
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xticks(HORIZONS)
        ax.set_xlabel("Forecast horizon (cycles)")
        ax.grid(axis="y", color="#dbe1e7", linewidth=.6)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("SOH RMSE (percentage points)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES/"rmse.png", dpi=250)
    fig.savefig(FIGURES/"rmse.pdf")
    plt.close(fig)


def main():
    selection = json.loads((PAPER/"selection.json").read_text())
    chosen = selection["chosen"]
    df = pd.read_csv(TABLES/"summary.csv")
    table = df.set_index(["split","method","H"]).sort_index()
    raw = pd.read_csv(TABLES/"all_metrics.csv")
    means = df.groupby(["split","method"]).rmse.mean()
    lines = [
        "# AnchorTrendFlow 在 CALCE 上的 50 步历史实验",
        "",
        f"按四种预测长度和三个种子等权的验证 RMSE 选出 **{LABELS[chosen]}**。"
        f"原版与该版本的验证均值分别为 {means['val','base']:.4f} 和 {means['val',chosen]:.4f}，"
        f"测试均值分别为 {means['test','base']:.4f} 和 {means['test',chosen]:.4f}。误差单位均为 SOH 百分点。",
        "",
        "在 CS2_38 上，所选配置的长预测更准确。30 步和 40 步在三个种子上均优于原版，"
        "10 步和 20 步的平均误差上升。四种长度采用相同的 26 个起点复核时也呈现这一趋势。"
        "原版参考模块介入前，流模型本身在 30、40 步的误差同样下降。"
        "验证集上，保持最后观测值的宏平均 RMSE 仍低于所选配置。测试集的经验区间覆盖率也明显低于名义水平。",
        "",
        "![验证集和测试集 RMSE，误差棒为三个种子间的样本标准差](figures/rmse.png)",
        "",
        "## 实验设置",
        "",
        "训练使用 CS2_35、CS2_36，验证使用 CS2_37，测试使用 CS2_38。输入为过去 50 个记录循环的 SOH 和八个健康因子。"
        "允许同一电池的历史跨采集段，沿用已存的因果补值与训练集标准化器。只接收锚点和未来标签均有效的窗口。"
        "各预测长度的训练窗口为 601、297、142、54 个，验证窗口为 266、117、61、21 个，测试窗口为 225、127、71、26 个。",
        "",
        "每个预测长度从头训练各自的四层 DiT，使用多尺度趋势卷积编码器、16 维隐空间、一个注意力头、AdamW 和余弦学习率。"
        "初始设定学习率 0.001，预热 100 次更新，每批 32 个窗口，训练 500 轮，种子为 0、1、2。"
        "使用相同的标准高斯起点、仿射流匹配、Dopri5 采样、原版三近邻参考轨迹模块。"
        "对每个窗口的 10 条轨迹取逐步中位数，逐种子计算全部窗口与预测步的 RMSE 和 MAE，再求种子均值。"
        "原版与主要消融组均启用 CUDA 图重放前向和反向计算。历史注意力来自初始独立实验，使用常规执行。",
        "",
        "## 模型和损失",
        "",
        "令第 k 步的标准化目标偏移为 $y_k$，起始噪声为 $z_k$，插值状态为 $x_{t,k}=(1-t)z_k+t y_k$。"
        "原模型以 DiT 直接估计速度 $y_k-z_k$。尺度分解版本先用训练标签估计每个预测步相对锚点的均方根 $s_k$，并设 $q_k=(1-t)^2+t^2s_k^2$。",
        "",
        r"$$v_{\theta,k}=\frac{t s_k^2-(1-t)}{q_k}x_{t,k}+\frac{s_k}{\sqrt{q_k}}F_{\theta,k}(x_t,t,c).$$",
        "",
        "噪声与目标独立且噪声均值为零，第一项是将目标速度在当前状态上作过原点最小二乘投影的结果。第二项由原 DiT 学习归一化余量。"
        "该参数化同时参与训练和 ODE 积分，仅作用于未来位置。历史位置速度固定为零。"
        f"原版与尺度分解版本可训练参数量分别为 {selection['trainable_parameters']['base']:,} 和 {selection['trainable_parameters']['scale']:,}。",
        "",
        r"锚点损失使用流场的终点估计 $\hat y_k=x_{t,k}+(1-t)v_{\theta,k}$，在原流匹配损失上增加下式，其中 B 是批量大小。",
        "",
        r"$$\mathcal L_{a}=\frac{\lambda}{B(50+H)}\sum_{i=1}^{B}\sum_{k=1}^{H}(k/10)^2\hat y_{i,k}^2.$$",
        "",
        "这项约束会把远期变化幅度向零收缩，可能低估真实的快速衰退。固定约束组取 λ=1。"
        "观察长预测的验证偏差后，追加样本量自适应探索。采用启发式 λ=max(1,10H/N)，N 是该长度的训练窗口数。"
        "四组 λ 依次为 1、1、2.1127 和 7.4074。10、20 步与固定约束组合完全同配置，共用相同权重及预测。"
        "选择完成并查看测试结果后，追加原速度场配合相同自适应损失的对照，用来评估速度场本身的贡献。该组单独报告，"
        "10、20 步复用固定锚点损失组的运行。"
        "历史注意力组另以未来位置为查询、历史水平及差分为键值，通过零初始化门控注入 DiT。",
        "",
        "## 消融结果",
        "",
        "每行使用同一个方法规则覆盖全部预测长度。宏平均等权计算，短窗口数量不会增加该任务的权重。",
    ]
    for split, title in [("val","验证"),("test","测试")]:
        lines += ["",f"**{title}集 RMSE**","","| 版本 | 10 | 20 | 30 | 40 | 宏平均 |","|---|---:|---:|---:|---:|---:|"]
        for m, label in LABELS.items():
            values = table.loc[(split,m)].rmse
            lines.append("| " + label + " | " + " | ".join(f"{v:.4f}" for v in values) + f" | {values.mean():.4f} |")
        baseline = table.loc[(split,"base")].persistence_rmse
        lines.append("| 保持最后观测值 | " + " | ".join(f"{v:.4f}" for v in baseline) + f" | {baseline.mean():.4f} |")
    lines += ["","## 组件贡献","",
              f"仅使用自适应锚点损失时，测试宏平均 RMSE 为 {means['test','support_loss']:.4f}，"
              f"再采用尺度分解后为 {means['test','support']:.4f}。"
              "主要改善来自训练期锚点约束。在相同约束下，速度场分解带来的额外收益较小，且随预测长度变化。"
              "这些结果支持在当前数据划分上报告长预测误差下降，尚不足以归因于速度场分解单独带来的稳定提升。",
              "","## 所选方案与原版的配对比较","",
              "测试误差以均值 ± 样本标准差列出。降幅为正表示 RMSE 下降，负值表示上升。胜出次数按同种子配对计算。","",
              "| 步数 | 原版 RMSE | 所选 RMSE | 降幅 | 原版 MAE | 所选 MAE | 胜出次数 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    pairs = raw[raw.split=="test"].pivot(index=["H","seed"], columns="method", values="rmse")
    for h in HORIZONS:
        a, b = table.loc["test","base",h], table.loc["test",chosen,h]
        wins = (pairs.loc[h,chosen] < pairs.loc[h,"base"]).sum()
        lines.append(f"| {h} | {a.rmse:.4f} ± {a.rmse_sd:.4f} | {b.rmse:.4f} ± {b.rmse_sd:.4f} | "
                     f"{100*(1-b.rmse/a.rmse):+.1f}% | {a.mae:.4f} | {b.mae:.4f} | {wins}/3 |")
    lines += ["","## 参考轨迹模块介入前的误差","",
              "原版的参考模块把每条采样轨迹平移相同的量，逐步方差保持不变。"
              r"设 $r$ 为训练库参考，$g$ 为依赖历史距离和采样方差的流模型权重，$m'$ 为归档预测中位数。"
              r"重新计算 $r,g$ 后，由 $m=r+(m'-r)/g$ 反推流模型中位数。"
              "下表为反推估计，存在浮点舍入误差。已逐次核对重新平移后与保存样本一致。",
              "",
              "| 步数 | 原版流模型 RMSE | 所选流模型 RMSE | 原版流模型 MAE | 所选流模型 MAE |",
              "|---:|---:|---:|---:|---:|"]
    for h in HORIZONS:
        a, b = table.loc["test","base",h], table.loc["test",chosen,h]
        lines.append(f"| {h} | {a.raw_rmse:.4f} | {b.raw_rmse:.4f} | {a.raw_mae:.4f} | {b.raw_mae:.4f} |")
    lines += ["","## 共有起点与分布质量","",
              "下表每格依次为原版和所选方案。共同起点 RMSE 只使用四组都可用的 26 个测试起点。其余三项使用各组全部测试窗口。"
              "覆盖率采用第 10 至第 90 百分位的经验区间，名义覆盖率为 80%。区间宽度与经验分布 CRPS 均以 SOH 百分点计，CRPS 越小越好。","",
              "| 步数 | 共同起点 RMSE | 覆盖率 | 区间宽度 | CRPS |","|---:|---:|---:|---:|---:|"]
    for h in HORIZONS:
        a, b = table.loc["test","base",h], table.loc["test",chosen,h]
        assert a.common_windows == b.common_windows == 26
        lines.append(f"| {h} | {a.common_rmse:.4f} / {b.common_rmse:.4f} | {a.coverage:.1%} / {b.coverage:.1%} | "
                     f"{a.width_pp:.4f} / {b.width_pp:.4f} | {a.crps_pp:.4f} / {b.crps_pp:.4f} |")
    lines += ["","## 解释范围和复核","",
              "训练与测试按电池隔离。验证和测试各只有一块电池，窗口重叠，随机种子只描述同一数据划分上的训练和采样波动。"
              "开发中已经查看过该测试电池的既往结果，样本量规则也经过验证集探索。上述比较限于当前划分和候选范围，跨电池泛化仍待独立验证。",
              "",
              "每次运行均复核权重加载、训练参考库、速度掩码、训练与缓存推理一致性、预测窗口身份、原始标签、采样形状和误差。"
              "selection.json 给出验证选择，[逐种子指标](tables/all_metrics.csv)与[逐步误差](tables/by_lead.csv)保存在 tables 目录。"
              "每次运行的权重、参考库、配置、日志及采样结果保存在 [runs](runs/) 下。"
              "四种预测长度的[所选权重](runs/velocity_anchor_adaptive/)和[原版对照](runs/original/)均按预测长度与种子命名。"
              "以下命令从项目根目录执行，训练脚本会复用完整运行。","",
              "~~~powershell",
              r".\.venv\Scripts\python.exe scripts/legacy/dit_ablation/run_calce_history_attention.py",
              r".\.venv\Scripts\python.exe scripts/legacy/dit_ablation/run_dit_ablation.py",
              r".\.venv\Scripts\python.exe scripts/legacy/dit_ablation/summarize_dit_ablation.py",
              r".\.venv\Scripts\python.exe scripts/legacy/dit_ablation/report_dit_ablation.py",
              "~~~",""]
    (PAPER / "report.md").write_text("\n".join(lines), encoding="utf-8")
    figure(table, chosen)


if __name__ == "__main__":
    main()
