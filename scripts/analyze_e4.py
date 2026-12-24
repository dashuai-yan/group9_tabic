#!/usr/bin/env python3
"""Summarize E4 TabICL v1 / v1.1 / v2 comparison.

Reads results/e4/E4_tabicl_versions.csv and writes:
- results/e4/E4_summary.csv (per-dataset wide table)
- results/e4/E4_analysis.md (overall findings and caveats)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "results" / "e4" / "E4_tabicl_versions.csv"
OUT = ROOT / "results" / "e4"
VERSION_MAP = {"tabicl": "v1", "tabicl-v1.1": "v1.1", "tabicl-v2": "v2"}
VERSIONS = ["v1", "v1.1", "v2"]


def compare(a: pd.Series, b: pd.Series) -> tuple[int, int, int]:
    diff = b - a
    return int((diff > 1e-12).sum()), int((diff.abs() <= 1e-12).sum()), int((diff < -1e-12).sum())


def main() -> None:
    df = pd.read_csv(CSV)
    df["version"] = df["model"].map(VERSION_MAP)
    if df["version"].isna().any():
        raise ValueError("Unknown model label in E4 CSV")
    if len(df) != 72 or (df["status"] == "success").sum() != 72:
        raise ValueError(f"E4 incomplete: {len(df)} rows, {(df['status'] == 'success').sum()} success")

    wide = df.pivot_table(index="dataset", columns="version", values="accuracy", aggfunc="mean")[VERSIONS]
    spread = df.pivot_table(index="dataset", columns="version", values="accuracy", aggfunc="std")[VERSIONS]
    meta = df.groupby("dataset")[["n_train", "n_features", "n_classes"]].first()

    summary = meta.join(wide, how="inner")
    summary = summary.join(spread.add_suffix("_std"), how="left")
    summary = summary.rename(columns={
        "v1": "acc_v1", "v1.1": "acc_v1_1", "v2": "acc_v2",
        "v1_std": "std_v1", "v1.1_std": "std_v1_1", "v2_std": "std_v2",
    })
    summary["delta_v1_1_vs_v1_pp"] = (summary["acc_v1_1"] - summary["acc_v1"]) * 100
    summary["delta_v2_vs_v1_1_pp"] = (summary["acc_v2"] - summary["acc_v1_1"]) * 100
    summary["delta_v2_vs_v1_pp"] = (summary["acc_v2"] - summary["acc_v1"]) * 100
    summary["best_version"] = wide.idxmax(axis=1).map({"v1": "v1", "v1.1": "v1.1", "v2": "v2"})
    summary = summary.sort_values("n_train")
    summary.to_csv(OUT / "E4_summary.csv", index_label="dataset")

    overall = wide.mean()
    overall_pp = (overall - overall["v1"]) * 100
    c11 = compare(wide["v1"], wide["v1.1"])
    c2 = compare(wide["v1"], wide["v2"])
    c21 = compare(wide["v1.1"], wide["v2"])

    def wl(c: tuple[int, int, int]) -> str:
        return f"{c[0]} 胜 / {c[1]} 平 / {c[2]} 负"

    lines = [
        "# E4 TabICL v1 / v1.1 / v2 对比结果",
        "",
        "## 设置",
        "",
        "- 8 个 TALENT 数据集（<1K / 1K–10K / >10K 为 3/3/2），3 个 seed（0/1/2），`n_estimators=32`，只用训练集。",
        "- 3 个版本合计 72 次运行，全部成功。",
        "- 本实验不使用 `--timing`；CSV 中的 fit/predict 时间是单次记录，包含模型加载，不能作为正式计时结果，也不与论文中的耗时直接比较。",
        "",
        "## 总体准确率",
        "",
        "| 版本 | 平均准确率 | 相对 v1 的变化（百分点） | 与 v1 比较（8 个数据集均值） |",
        "|---|---:|---:|---|",
        f"| v1 | {overall['v1']:.4f} | 0.00 | - |",
        f"| v1.1 | {overall['v1.1']:.4f} | {overall_pp['v1.1']:+.2f} | {wl(c11)} |",
        f"| v2 | {overall['v2']:.4f} | {overall_pp['v2']:+.2f} | {wl(c2)} |",
        "",
        f"v2 相对 v1.1 的变化为 {overall_pp['v2'] - overall_pp['v1.1']:+.2f} 个百分点，按数据集均值为 {wl(c21)}（不构成一致优势）。",
        "",
        "## 逐数据集结果",
        "",
        "| 数据集 | v1 | v1.1 | v2 | v1.1−v1（pp） | v2−v1.1（pp） | v2−v1（pp） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, row in summary.iterrows():
        lines.append(
            f"| {ds} | {row['acc_v1']:.4f} | {row['acc_v1_1']:.4f} | {row['acc_v2']:.4f} | "
            f"{row['delta_v1_1_vs_v1_pp']:+.2f} | {row['delta_v2_vs_v1_1_pp']:+.2f} | {row['delta_v2_vs_v1_pp']:+.2f} |"
        )
    lines += [
        "",
        "## 观察",
        "",
        f"- v1.1 相对 v1 的总体平均提升为 {overall_pp['v1.1']:+.2f} 个百分点，8 个数据集中 {wl(c11)}；最大提升出现在 compass（{summary.loc['compass', 'delta_v1_1_vs_v1_pp']:+.2f}pp）。",
        f"- v2 相对 v1 的提升为 {overall_pp['v2']:+.2f} 个百分点，{wl(c2)}；但相对 v1.1 仅为 {overall_pp['v2'] - overall_pp['v1.1']:+.2f} 个百分点，{wl(c21)}，在 PizzaCutter3、qsar 等数据集上低于 v1.1。",
        "- v2 相对 v1 在 mfeat-fourier、compass、microaggregation2 等数据集上提升较大；但相对 v1.1 有胜有负，且这些差异只基于每个数据集 3 个 seed、8 个数据集，量级较小，适合作探索性观察，不宜据此作强结论。",
        "- E4 的 8 个数据集是从 E1 的 20 个中取 3/3/2，且 v2 权重（2026-02-12）晚于论文使用的版本时间线；报告应把它作为版本扩展分析，而不是对论文主表的复现。",
    ]
    (OUT / "E4_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string())
    print("\noverall")
    print(overall.round(6).to_string())
    print("v1.1-v1", c11, "v2-v1", c2, "v2-v1.1", c21)


if __name__ == "__main__":
    main()
