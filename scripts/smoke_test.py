"""环境自检：确认 GPU、TabICL v1、TabPFN v2、CatBoost、XGBoost 都能跑通。

运行前请在仓库根目录激活 .venv 并装好依赖；另外需要先准备 TabPFNv2 的原始权重：
    models/tabpfn-v2-classifier.ckpt
（下载自 https://huggingface.co/Prior-Labs/TabPFN-v2-clf ，不要用微调版）
"""
import os
import time
from pathlib import Path

# skrub / matplotlib / HF 默认把缓存写到用户目录；放到仓库 data/ 下，避免权限问题
REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SKB_DATA_DIRECTORY", str(REPO_ROOT / "data" / "skrub_data"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / "data" / "matplotlib"))
os.environ.setdefault("HF_HOME", str(REPO_ROOT / "data" / "hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from catboost import CatBoostClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tabicl import TabICLClassifier
from tabpfn import TabPFNClassifier
from xgboost import XGBClassifier
TABPFN_V2_CKPT = Path(
    os.environ.get(
        "TABPFN_V2_CKPT",
        REPO_ROOT / "models" / "tabpfn-v2-classifier.ckpt",
    )
)


def main() -> None:
    print("torch:", torch.__version__, "| cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    if not TABPFN_V2_CKPT.exists():
        raise FileNotFoundError(
            f"找不到 TabPFNv2 原始权重：{TABPFN_V2_CKPT}\n"
            "请从 https://huggingface.co/Prior-Labs/TabPFN-v2-clf 下载 "
            "tabpfn-v2-classifier.ckpt 放到 models/，"
            "或设置环境变量 TABPFN_V2_CKPT 指向该文件。"
        )

    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, random_state=0, stratify=y
    )

    models = [
        (
            "TabICL-v1",
            TabICLClassifier(
                checkpoint_version="tabicl-classifier-v1-20250208.ckpt",
                n_estimators=32,
                random_state=0,
            ),
        ),
        (
            "TabPFN-v2",
            TabPFNClassifier(
                model_path=str(TABPFN_V2_CKPT),
                n_estimators=32,
            ),
        ),
        ("CatBoost", CatBoostClassifier(verbose=0, random_seed=0)),
        (
            "XGBoost",
            XGBClassifier(n_estimators=100, random_state=0, eval_metric="logloss"),
        ),
    ]

    for name, model in models:
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        y_pred = model.predict(Xte)
        acc = accuracy_score(yte, y_pred)
        print(f"{name:10s} acc={acc:.4f} time={time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
