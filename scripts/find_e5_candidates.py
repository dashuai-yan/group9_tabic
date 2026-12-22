"""
E5 候选数据集筛选：从 OpenML-CC18 中找出不在 TALENT 里的分类数据集。

用法：
    python find_e5_candidates.py <TALENT数据集解压目录>

输出：
    e5_candidates.csv  —— 候选数据集（不在 TALENT 中，且规模合适）
    e5_maybe_overlap.csv —— 名字与 TALENT 相近、需要人工核对的数据集
"""
import os
import re
import sys

import openml
import pandas as pd

# ---------- 筛选条件（可按需要调整） ----------
MIN_N, MAX_N = 500, 50_000      # 样本数范围
MAX_FEATURES = 500              # 特征数上限（TabICL/TabPFNv2 都能处理）
MAX_CLASSES = 10                # 类别数上限（TabPFNv2 原生只支持 ≤10 类）
SUITE_ID = 99                   # OpenML-CC18


def norm(s: str) -> str:
    """名字归一化：小写、去掉非字母数字字符。"""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_talent_names(talent_dir: str) -> set:
    names = set()
    for d in os.listdir(talent_dir):
        if os.path.isdir(os.path.join(talent_dir, d)):
            names.add(norm(d))
    return names


def main():
    if len(sys.argv) < 2:
        print("用法: python find_e5_candidates.py <TALENT数据集解压目录>")
        sys.exit(1)

    talent = load_talent_names(sys.argv[1])
    print(f"TALENT 数据集数量: {len(talent)}")

    suite = openml.study.get_suite(SUITE_ID)
    tasks = openml.tasks.list_tasks(task_id=suite.tasks, output_format="dataframe")
    print(f"OpenML-CC18 任务数量: {len(tasks)}")

    rows = []
    for _, t in tasks.iterrows():
        name = str(t["name"])
        key = norm(name)
        exact = key in talent
        # 模糊匹配：一方名字包含另一方（长度≥4，避免误伤短名字）
        fuzzy = (not exact) and len(key) >= 4 and any(
            key in tn or (len(tn) >= 4 and tn in key) for tn in talent
        )
        rows.append({
            "did": int(t["did"]),
            "task_id": int(t["tid"]),
            "name": name,
            "n_samples": int(t.get("NumberOfInstances", 0) or 0),
            "n_features": int(t.get("NumberOfFeatures", 0) or 0) - 1,  # 去掉目标列
            "n_classes": int(t.get("NumberOfClasses", 0) or 0),
            "n_cat_features": int(t.get("NumberOfSymbolicFeatures", 0) or 0) - 1,
            "n_missing": int(t.get("NumberOfMissingValues", 0) or 0),
            "in_talent": exact,
            "maybe_in_talent": fuzzy,
        })

    df = pd.DataFrame(rows)
    size_ok = (
        df["n_samples"].between(MIN_N, MAX_N)
        & (df["n_features"] <= MAX_FEATURES)
        & (df["n_classes"] <= MAX_CLASSES)
    )

    candidates = df[size_ok & ~df["in_talent"] & ~df["maybe_in_talent"]]
    candidates = candidates.sort_values("n_samples")
    candidates.to_csv("e5_candidates.csv", index=False, encoding="utf-8-sig")

    maybe = df[size_ok & df["maybe_in_talent"]].sort_values("n_samples")
    maybe.to_csv("e5_maybe_overlap.csv", index=False, encoding="utf-8-sig")

    print(f"\n候选（确定不在 TALENT 中）: {len(candidates)} 个 -> e5_candidates.csv")
    print(candidates[["did", "name", "n_samples", "n_features",
                      "n_cat_features", "n_classes"]].to_string(index=False))
    print(f"\n需人工核对（名字相近）: {len(maybe)} 个 -> e5_maybe_overlap.csv")


if __name__ == "__main__":
    main()
