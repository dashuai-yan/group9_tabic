"""
统一运行脚本：CatBoost / XGBoost / TabICL(v1) / TabPFNv2 —— 负责人：D

同时用于：
  * E5：TALENT 之外的 OpenML 数据集（自动下载，64/16/20 分层划分，seed 决定划分）
  * E1：TALENT 数据集（使用官方固定划分，seed 只影响模型）

用法示例：
  # E5：默认 8 个数据集，3 个 seed
  python run_baselines.py --source openml --exp E5 --seeds 0 1 2

  # E1：TALENT 中指定的数据集（树模型 1 个 seed）
  python run_baselines.py --source talent --talent-dir benchmark_dataset ^
      --datasets kc1 credit --exp E1 --seeds 0

  # E5 的 TabICL / TabPFNv2（需要 GPU）
  python run_baselines.py --source openml --exp E5 --models tabicl tabpfn --device gpu

  # TabICL 版本对照（例：madelon 上用 v1.1 和 v2 权重）
  python run_baselines.py --source openml --exp E5 --datasets 1485 --models tabicl ^
      --device gpu --tabicl-ckpt v1.1 --out results/e5/E5_tabicl_versions.csv

  # 正式计时（在共用机器上跑）：预热 1 次 + 3 次取中位数
  python run_baselines.py --source openml --exp E5 --timing

结果逐行追加写入 CSV（默认 results/<exp>_baselines.csv）。
status 取值按 protocol：success / OOM / timeout / failed。
已成功（success，旧结果里的 ok 也算）的 run_id 会自动跳过，中断后重跑即可续上。
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# E5 数据集（OpenML dataset ID），已核对均不在 TALENT 中
E5_DIDS = [188, 6332, 40994, 469, 38, 1485, 1486, 1590]

FIELDS = [
    "run_id", "dataset", "model", "seed", "n_train", "n_features", "n_classes",
    "accuracy", "fit_time", "predict_time", "peak_mem", "status", "notes",
    "machine", "commit",
]

SUCCESS_STATUSES = {"success", "ok"}   # ok 是旧版脚本写的，兼容已有 CSV

EARLY_STOPPING_ROUNDS = 50
MAX_ROUNDS = 1000


# =====================================================================
# 数据加载
# =====================================================================
def split_64_16_20(X, y, seed):
    """仿照 TALENT：先切 20% 测试，再从剩余中切 20%（=总体 16%）验证。"""
    X_tmp, X_te, y_tmp, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tmp, y_tmp, test_size=0.2, random_state=seed, stratify=y_tmp)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def _drop_empty_columns(X, cat_cols):
    """删除整列都是缺失值的特征（例如 sick 的 TBG），它们不含信息，还会让 XGBoost 报错。"""
    empty = [c for c in X.columns if X[c].isna().all()]
    if empty:
        print(f"  [提示] 删除全缺失列: {empty}")
    X = X.drop(columns=empty)
    return X, [c for c in cat_cols if c not in empty]


def _finalize_types(X, cat_cols):
    """类别列 -> category；其余列 -> float。"""
    X = X.copy()
    for c in X.columns:
        if c in cat_cols:
            col = X[c].astype(object)
            col = col.where(col.notna(), None).map(lambda v: None if v is None else str(v))
            col = col.replace({"nan": None, "None": None})
            X[c] = pd.Categorical(col)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X


def load_openml(did, seed):
    import openml
    ds = openml.datasets.get_dataset(did)
    X, y, cat_ind, _ = ds.get_data(target=ds.default_target_attribute)

    mask = y.notna().to_numpy()
    X = X[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)

    cat_cols = [c for c, is_cat in zip(X.columns, cat_ind) if is_cat]
    cat_cols += [c for c in X.columns
                 if c not in cat_cols and X[c].dtype in (object, bool)]
    X = _finalize_types(X, cat_cols)
    X, cat_cols = _drop_empty_columns(X, cat_cols)
    y = LabelEncoder().fit_transform(y.astype(str))

    name = f"openml_{did}_{ds.name}"
    return (name, *split_64_16_20(X, y, seed), cat_cols)


def load_talent(talent_dir, name):
    """读取 TALENT 格式：N_{part}.npy（数值）、C_{part}.npy（类别）、y_{part}.npy。"""
    d = Path(talent_dir) / name
    if not d.is_dir():
        raise FileNotFoundError(f"找不到 TALENT 数据集文件夹: {d}")

    info_path = d / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if "regression" in str(info.get("task_type", "")).lower():
            raise ValueError(f"{name} 是回归任务，跳过")

    def load(prefix, part):
        p = d / f"{prefix}_{part}.npy"
        return np.load(p, allow_pickle=True) if p.exists() else None

    frames, ys = [], []
    n_num = n_cat = 0
    for part in ["train", "val", "test"]:
        N, C, y = load("N", part), load("C", part), load("y", part)
        if y is None:
            raise FileNotFoundError(f"{d} 中缺少 y_{part}.npy")
        cols = {}
        if N is not None:
            n_num = N.shape[1]
            for i in range(n_num):
                cols[f"n{i}"] = N[:, i]
        if C is not None:
            n_cat = C.shape[1]
            for i in range(n_cat):
                cols[f"c{i}"] = C[:, i]
        frames.append(pd.DataFrame(cols))
        ys.append(np.asarray(y).astype(str))

    cat_cols = [f"c{i}" for i in range(n_cat)]
    # 三个划分合在一起统一类别取值，再拆开，保证 train/val/test 的类别编码一致
    sizes = [len(f) for f in frames]
    X_all = _finalize_types(pd.concat(frames, ignore_index=True), cat_cols)
    X_all, cat_cols = _drop_empty_columns(X_all, cat_cols)
    y_all = LabelEncoder().fit_transform(np.concatenate(ys))

    idx = np.cumsum([0] + sizes)
    Xs = [X_all.iloc[idx[i]:idx[i + 1]].reset_index(drop=True) for i in range(3)]
    ys = [y_all[idx[i]:idx[i + 1]] for i in range(3)]
    return (name, Xs[0], Xs[1], Xs[2], ys[0], ys[1], ys[2], cat_cols)


# =====================================================================
# 模型（默认超参数 + 验证集早停）
# =====================================================================
def _cb_prep(X, cat_cols):
    """CatBoost 要求类别列是字符串且不能有 NaN：缺失值显式替换成 "nan" 字符串。
    （pandas 3 中 astype(str) 会保留 NaN，所以不能只用 astype(str)。）"""
    X = X.copy()
    for c in cat_cols:
        col = X[c].astype(object)
        X[c] = col.where(col.notna(), "nan").map(str).astype(object)
    return X


def make_catboost(seed, n_classes, cat_cols, device, threads):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(
        iterations=MAX_ROUNDS,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        loss_function="MultiClass" if n_classes > 2 else "Logloss",
        random_seed=seed,
        thread_count=threads if threads else -1,
        task_type="GPU" if device == "gpu" else "CPU",
        verbose=0,
    )

    def fit(X_tr, y_tr, X_va, y_va):
        model.fit(_cb_prep(X_tr, cat_cols), y_tr, cat_features=cat_cols,
                  eval_set=(_cb_prep(X_va, cat_cols), y_va), use_best_model=True)

    def predict(X):
        return np.asarray(model.predict(_cb_prep(X, cat_cols))).ravel().astype(int)

    def info():
        return (f"default params, early stop {EARLY_STOPPING_ROUNDS} on val, "
                f"best_round={model.get_best_iteration()}")

    return fit, predict, info


def make_xgboost(seed, n_classes, cat_cols, device, threads):
    from xgboost import XGBClassifier
    model = XGBClassifier(
        n_estimators=MAX_ROUNDS,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="mlogloss" if n_classes > 2 else "logloss",
        random_state=seed,
        n_jobs=threads,
        device="cuda" if device == "gpu" else "cpu",
    )

    def fit(X_tr, y_tr, X_va, y_va):
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    def predict(X):
        return model.predict(X).astype(int)

    def info():
        return (f"default params, early stop {EARLY_STOPPING_ROUNDS} on val, "
                f"best_round={model.best_iteration}")

    return fit, predict, info


# ---------- 表格基础模型（只用训练集，不用验证集，与原文一致） ----------
TABICL_CKPTS = {                                   # --tabicl-ckpt 可选的权重
    "v1": "tabicl-classifier-v1-20250208.ckpt",     # 原论文版本（默认）
    "v1.1": "tabicl-classifier-v1.1-20250506.ckpt",
    "v2": "tabicl-classifier-v2-20260212.ckpt",
}
TABICL_CKPT = TABICL_CKPTS["v1"]   # 运行时按 --tabicl-ckpt 改写（新版包默认是 v2）
TABPFN_CKPT = "tabpfn-v2-classifier.ckpt"   # 原始 TabPFNv2 权重（新版包默认的是在真实数据上微调过的 v2 变体）
TABPFN_PATH = None   # --tabpfn-path 指定本地权重文件（如 models/tabpfn-v2-classifier.ckpt）；不指定则用 Hugging Face 缓存
N_ENSEMBLE = 32                                   # 原文：32 次打乱/预处理集成
TABPFN_MAX_TRAIN = 30_000                         # 原文：TabPFNv2 训练集子采样到 30K


def _to_numeric(X, cat_cols):
    """类别列 -> 整数编码（缺失为 NaN），train/val/test 编码一致（类别取值已统一）。"""
    X = X.copy()
    for c in cat_cols:
        codes = X[c].cat.codes.astype(float)
        X[c] = codes.where(codes >= 0, np.nan)
    return X.to_numpy(dtype=np.float32)


def _pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "?"


def _cuda(device):
    return "cuda" if device == "gpu" else "cpu"


def make_tabicl(seed, n_classes, cat_cols, device, threads):
    from tabicl import TabICLClassifier
    model = TabICLClassifier(
        n_estimators=N_ENSEMBLE,
        checkpoint_version=TABICL_CKPT,
        device=_cuda(device),
        random_state=seed,
    )

    def fit(X_tr, y_tr, X_va, y_va):
        model.fit(_to_numeric(X_tr, cat_cols), y_tr)

    def predict(X):
        return np.asarray(model.predict(_to_numeric(X, cat_cols))).astype(int)

    def info():
        return (f"tabicl=={_pkg_version('tabicl')}, ckpt={TABICL_CKPT}, "
                f"n_estimators={N_ENSEMBLE}, train only (no val)")

    return fit, predict, info


def make_tabpfn(seed, n_classes, cat_cols, device, threads):
    import tabpfn
    from tabpfn import TabPFNClassifier
    kwargs = dict(n_estimators=N_ENSEMBLE, device=_cuda(device), random_state=seed,
                  ignore_pretraining_limits=True)
    try:  # 新版 tabpfn 默认不是 v2，这里显式指定 v2，并选用原始（未微调）的 v2 权重
        from tabpfn.constants import ModelVersion
        if TABPFN_PATH:
            model_path = str(Path(TABPFN_PATH).resolve())
            where = f"path={TABPFN_PATH}"
        else:
            from tabpfn.model_loading import prepend_cache_path
            model_path = prepend_cache_path(TABPFN_CKPT)
            where = "hf-cache"
        model = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, model_path=model_path, **kwargs)
        version_note = f"ModelVersion.V2, ckpt={TABPFN_CKPT} ({where})"
    except ImportError:
        model = TabPFNClassifier(**kwargs)
        version_note = "package default (check it is v2!)"
    state = {"sub": None}

    def fit(X_tr, y_tr, X_va, y_va):
        Xn = _to_numeric(X_tr, cat_cols)
        if len(y_tr) > TABPFN_MAX_TRAIN:
            idx = np.random.default_rng(seed).choice(len(y_tr), TABPFN_MAX_TRAIN, replace=False)
            Xn, y_tr = Xn[idx], y_tr[idx]
            state["sub"] = TABPFN_MAX_TRAIN
        model.fit(Xn, y_tr)

    def predict(X):
        return np.asarray(model.predict(_to_numeric(X, cat_cols))).astype(int)

    def info():
        sub = f", subsampled train to {state['sub']}" if state["sub"] else ""
        return (f"tabpfn=={_pkg_version('tabpfn')}, {version_note}, "
                f"n_estimators={N_ENSEMBLE}, train only (no val){sub}")

    return fit, predict, info


MODELS = {"catboost": make_catboost, "xgboost": make_xgboost,
          "tabicl": make_tabicl, "tabpfn": make_tabpfn}
GPU_MODELS = {"tabicl", "tabpfn"}


# =====================================================================
# 工具：内存峰值、机器信息、git commit
# =====================================================================
class PeakRSS:
    """后台线程采样进程内存（RSS），记录 fit+predict 期间相对起点的峰值增量（MB）。"""

    def __init__(self, interval=0.02):
        self.proc = psutil.Process()
        self.interval = interval

    def __enter__(self):
        self.base = self.peak = self.proc.memory_info().rss
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __exit__(self, *exc):
        self._stop = True
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)

    @property
    def delta_mb(self):
        return (self.peak - self.base) / 2 ** 20


class PeakGPU:
    """记录 PyTorch 在 GPU 上的显存峰值（MB）。"""

    def __enter__(self):
        import torch
        self.torch = torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        return self

    def __exit__(self, *exc):
        self.torch.cuda.synchronize()
        self.delta_mb = self.torch.cuda.max_memory_allocated() / 2 ** 20


def _gpu_name():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "nogpu"


def machine_info(device):
    cpu = platform.processor() or platform.machine()
    gpu = _gpu_name() if device == "gpu" else "-"
    return f"{platform.node()}|{cpu}|{gpu}|{device}"


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


# =====================================================================
# 运行
# =====================================================================
def load_done(out_path):
    if not out_path.exists():
        return set()
    df = pd.read_csv(out_path)
    return set(df.loc[df["status"].isin(SUCCESS_STATUSES), "run_id"])


def append_row(out_path, row):
    new = not out_path.exists()
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def run_one(data, model_name, seed, args):
    global TABICL_CKPT, TABPFN_PATH, TABPFN_MAX_TRAIN
    TABICL_CKPT = TABICL_CKPTS[getattr(args, "tabicl_ckpt", "v1")]  # 子进程里也要设置
    TABPFN_PATH = getattr(args, "tabpfn_path", None)
    TABPFN_MAX_TRAIN = getattr(args, "tabpfn_max_train", 30_000)
    name, X_tr, X_va, X_te, y_tr, y_va, y_te, cat_cols = data
    n_classes = int(len(np.unique(np.concatenate([y_tr, y_va, y_te]))))
    factory = MODELS[model_name]

    repeats = 3 if args.timing else 1
    use_gpu_mem = model_name in GPU_MODELS and args.device == "gpu"
    MemMeter = PeakGPU if use_gpu_mem else PeakRSS
    mem_note = "GPU max_memory_allocated (MB)" if use_gpu_mem else "process RSS delta (MB)"

    if args.timing:  # 预热 1 次，不计入结果
        fit, predict, _ = factory(seed, n_classes, cat_cols, args.device, args.threads)
        fit(X_tr, y_tr, X_va, y_va)
        predict(X_te)

    fit_times, pred_times, mems = [], [], []
    for _ in range(repeats):
        fit, predict, info = factory(seed, n_classes, cat_cols, args.device, args.threads)
        with MemMeter() as mem:
            t0 = time.perf_counter()
            fit(X_tr, y_tr, X_va, y_va)
            t1 = time.perf_counter()
            y_pred = predict(X_te)
            t2 = time.perf_counter()
        fit_times.append(t1 - t0)
        pred_times.append(t2 - t1)
        mems.append(mem.delta_mb)

    acc = accuracy_score(y_te, y_pred)
    notes = (f"{info()}, n_cat={len(cat_cols)}, "
             f"timing={'median of 3 (+1 warmup)' if args.timing else 'single run'}, "
             f"peak_mem={mem_note}")
    return {
        "dataset": name,
        "n_train": len(y_tr),
        "n_features": X_tr.shape[1],
        "n_classes": n_classes,
        "accuracy": round(acc, 6),
        "fit_time": round(float(np.median(fit_times)), 4),
        "predict_time": round(float(np.median(pred_times)), 4),
        "peak_mem": round(float(np.median(mems)), 1),
        "status": "success",
        "notes": notes,
    }


class ChildError(Exception):
    """子进程里发生的错误（消息里已带原始异常类型）。"""


class RunTimeout(Exception):
    """单次运行超过 --timeout 秒，子进程已被终止。"""


def classify_failure(e):
    """按 protocol 把失败分成 OOM / timeout / failed。"""
    if isinstance(e, RunTimeout):
        return "timeout"
    msg = str(e).lower()
    if "out of memory" in msg or "outofmemory" in msg or "memory allocation failed" in msg:
        return "OOM"
    return "failed"


def _child(q, data, model_name, seed, args):
    """在独立子进程里跑一次（GPU 模型用）：显存出错不会污染后续运行，进程退出后显存全部释放。"""
    try:
        q.put(("ok", run_one(data, model_name, seed, args)))
    except BaseException as e:  # noqa: BLE001
        q.put(("err", f"{type(e).__name__}: {e}"))


def run_isolated(data, model_name, seed, args):
    import multiprocessing as mp
    import queue
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_child, args=(q, data, model_name, seed, args))
    proc.start()
    start = time.perf_counter()
    limit = getattr(args, "timeout", None)
    result = None
    while result is None:
        try:
            result = q.get(timeout=2)
        except queue.Empty:
            if not proc.is_alive():
                break
            if limit and time.perf_counter() - start > limit:
                proc.terminate()
                proc.join()
                raise RunTimeout(f"timeout after {limit}s (process terminated)")
    proc.join()
    if result is None:
        raise ChildError(f"子进程异常退出（exit code {proc.exitcode}），可能是显存或内存不足")
    status, payload = result
    if status == "err":
        raise ChildError(payload)
    return payload


def _one_line(msg, limit=300):
    return " ".join(str(msg).split())[:limit]


def main():
    p = argparse.ArgumentParser(description="CatBoost / XGBoost 基线运行脚本")
    p.add_argument("--source", choices=["openml", "talent"], required=True)
    p.add_argument("--datasets", nargs="*",
                   help="openml: dataset ID；talent: 文件夹名。openml 不填则默认跑 E5 的 8 个")
    p.add_argument("--talent-dir", default="benchmark_dataset")
    p.add_argument("--models", nargs="+", default=["catboost", "xgboost"],
                   choices=list(MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--exp", default="E5", help="实验编号，用于 run_id 和输出文件名")
    p.add_argument("--out", default=None, help="输出 CSV 路径")
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--threads", type=int, default=None, help="线程数，默认用满")
    p.add_argument("--tabicl-ckpt", choices=list(TABICL_CKPTS), default="v1",
                   help="TabICL 权重版本：v1（原论文，默认）/ v1.1 / v2；非 v1 时模型名记为 tabicl-<版本>")
    p.add_argument("--tabpfn-path", default=None,
                   help="TabPFNv2 原始权重的本地路径，如 models/tabpfn-v2-classifier.ckpt；不填用 HF 缓存")
    p.add_argument("--tabpfn-max-train", type=int, default=30_000,
                   help="TabPFNv2 训练集子采样上限，默认 30000（原文）；显存不够时可降低，模型名会记为 tabpfn-subXk")
    p.add_argument("--timeout", type=float, default=None,
                   help="TabICL/TabPFNv2 单次运行的时间上限（秒），超时记为 timeout")
    p.add_argument("--timing", action="store_true",
                   help="正式计时：预热 1 次 + 3 次取中位数")
    args = p.parse_args()

    if args.source == "openml":
        datasets = [int(d) for d in args.datasets] if args.datasets else E5_DIDS
    else:
        if not args.datasets:
            p.error("--source talent 时必须用 --datasets 指定数据集文件夹名")
        datasets = args.datasets

    out_path = Path(args.out or f"results/{args.exp}_baselines.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path)
    machine, commit = machine_info(args.device), git_commit()

    talent_cache = {}
    for ds in datasets:
        for seed in args.seeds:
            # openml：每个 seed 一种划分；talent：固定官方划分
            try:
                if args.source == "openml":
                    data = load_openml(ds, seed)
                else:
                    if ds not in talent_cache:
                        talent_cache[ds] = load_talent(args.talent_dir, ds)
                    data = talent_cache[ds]
                ds_name = data[0]
            except Exception as e:
                ds_name = str(ds)
                for m in args.models:
                    run_id = f"{args.exp}_{ds_name}_{m}_s{seed}"
                    print(f"[数据加载失败] {run_id}: {e}")
                    append_row(out_path, {
                        "run_id": run_id, "dataset": ds_name, "model": m, "seed": seed,
                        "status": "failed", "notes": _one_line(f"load error: {e}"),
                        "machine": machine, "commit": commit})
                continue

            for m in args.models:
                label = (f"tabicl-{args.tabicl_ckpt}"
                         if m == "tabicl" and args.tabicl_ckpt != "v1" else m)
                if m == "tabpfn" and args.tabpfn_max_train != 30_000:
                    label = f"tabpfn-sub{args.tabpfn_max_train // 1000}k"  # 偏离原文设置，单独标记
                run_id = f"{args.exp}_{ds_name}_{label}_s{seed}"
                if run_id in done:
                    print(f"[跳过] {run_id}（已完成）")
                    continue
                row = {"run_id": run_id, "model": label, "seed": seed,
                       "machine": machine, "commit": commit}
                try:
                    if m in GPU_MODELS:
                        row.update(run_isolated(data, m, seed, args))
                    else:
                        row.update(run_one(data, m, seed, args))
                    print(f"[完成] {run_id}: acc={row['accuracy']:.4f}, "
                          f"fit={row['fit_time']:.2f}s, pred={row['predict_time']:.3f}s")
                except Exception as e:
                    msg = _one_line(e if isinstance(e, (ChildError, RunTimeout))
                                    else f"{type(e).__name__}: {e}")
                    row.update({"dataset": ds_name, "status": classify_failure(e), "notes": msg})
                    print(f"[{row['status']}] {run_id}: {msg[:150]}")
                append_row(out_path, row)

    print(f"\n结果已写入 {out_path}")


if __name__ == "__main__":
    main()
