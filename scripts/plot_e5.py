"""
E5 结果汇总与作图 —— 负责人：D

读取 run_baselines.py 输出的 CSV（只用 status=success 的行，旧结果的 ok 也算，同一 run_id 取最后一次），
输出：
  * <outdir>/e5_summary.csv   每个数据集 × 模型的准确率均值、标准差、seed 数
  * <outdir>/e5_accuracy.png  分组柱状图（误差棒 = 标准差），用于报告和 PPT

用法：
  python scripts/plot_e5.py results/e5/E5_baselines.csv results/e5/E5_tabpfn_kaggle.csv --outdir results/e5
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 数据集按训练样本数从小到大排列，显示名缩短
DATASETS = [
    ("cylinder-bands", "cylinder-bands"),
    ("climate-model-simulation-crashes", "climate"),
    ("eucalyptus", "eucalyptus"),
    ("analcatdata_dmft", "dmft"),
    ("madelon", "madelon"),
    ("sick", "sick"),
    ("nomao", "nomao"),
    ("adult", "adult"),
]
# 模型顺序与颜色固定（不随数据变化）
MODELS = [
    ("tabicl", "TabICL (v1)", "#257de0"),
    ("tabpfn", "TabPFNv2", "#f47230"),
    ("catboost", "CatBoost", "#00b894"),
    ("xgboost", "XGBoost", "#f2a600"),
]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def summarize(csv_paths):
    df = pd.concat([pd.read_csv(c) for c in csv_paths], ignore_index=True)
    ok = df[df["status"].isin(["success", "ok"])].drop_duplicates("run_id", keep="last").copy()
    # dataset 列形如 openml_188_eucalyptus → 取名字部分
    ok["ds"] = ok["dataset"].str.split("_", n=2).str[-1]
    # 显存不足时降低了子采样上限的 TabPFNv2（tabpfn-subXk）也画在 TabPFNv2 一栏，图注里说明
    ok["model"] = ok["model"].str.replace(r"^tabpfn-sub\d+k$", "tabpfn", regex=True)
    g = (ok.groupby(["ds", "model"])["accuracy"]
           .agg(mean="mean", std="std", n_seeds="count").reset_index())
    return g


def plot(summary, out_png):
    n_ds, n_m = len(DATASETS), len(MODELS)
    width = 0.8 / n_m
    x = np.arange(n_ds)

    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
    for j, (key, label, color) in enumerate(MODELS):
        offs = x - 0.4 + width * (j + 0.5)
        means, stds = [], []
        for ds, _ in DATASETS:
            r = summary[(summary["ds"] == ds) & (summary["model"] == key)]
            means.append(r["mean"].iloc[0] if len(r) else np.nan)
            stds.append(r["std"].iloc[0] if len(r) and r["n_seeds"].iloc[0] > 1 else 0)
        means, stds = np.array(means), np.array(stds)
        have = ~np.isnan(means)
        ax.bar(offs[have], means[have], width * 0.88, color=color, label=label,
               edgecolor="white", linewidth=0.8, zorder=2)
        ax.errorbar(offs[have], means[have], yerr=stds[have], fmt="none",
                    ecolor=TEXT2, elinewidth=0.9, capsize=2, zorder=3)
        for xi in offs[~have]:  # 缺失的结果标注出来，而不是留空
            ax.text(xi, 0.02, "n/a", rotation=90, ha="center", va="bottom",
                    fontsize=7, color=TEXT2, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([short for _, short in DATASETS], color=TEXT, fontsize=9)
    ax.set_ylabel("Test accuracy (mean ± std over 3 seeds)", color=TEXT, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="y", colors=TEXT2, labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=n_m, frameon=False, fontsize=8.5, loc="upper center",
              bbox_to_anchor=(0.5, 1.12), labelcolor=TEXT)
    ax.text(1.0, -0.13, "Datasets ordered by training size; n/a = not run (OOM)",
            transform=ax.transAxes, ha="right", fontsize=7, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out_png, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", help="一个或多个结果 CSV（如本机结果 + Kaggle 补跑结果）")
    ap.add_argument("--outdir", default="results/e5")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    summary = summarize(args.csv)
    summary.round(4).to_csv(out / "e5_summary.csv", index=False, encoding="utf-8")
    plot(summary, out / "e5_accuracy.png")

    wide = summary.assign(cell=summary.apply(
        lambda r: f"{r['mean']:.3f}±{0 if pd.isna(r['std']) else r['std']:.3f}", axis=1))
    print(wide.pivot(index="ds", columns="model", values="cell").to_string())
    print(f"\n已输出 {out / 'e5_summary.csv'} 和 {out / 'e5_accuracy.png'}")


if __name__ == "__main__":
    main()
