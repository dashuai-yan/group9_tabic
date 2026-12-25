#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成员 B：E1 TabICL v1 + TabPFNv2 独立实验脚本。"""

import argparse
import csv
import gc
import hashlib
import json
import multiprocessing as mp
import platform
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

DATASETS = [
    "analcatdata_authorship", "PizzaCutter3", "qsar", "autoUniv-au7-1100",
    "hill-valley", "baseball", "pc4", "pc3", "mfeat-fourier",
    "ozone-level-8hr", "led7", "twonorm", "JapaneseVowels", "pol",
    "compass", "microaggregation2", "FOREX_audusd-hour-High",
    "FOREX_audcad-hour-High", "volkert", "Cardiovascular-Disease-dataset",
]
FIELDS = [
    "run_id", "dataset", "model", "seed", "n_train", "n_features",
    "n_classes", "accuracy", "fit_time", "predict_time", "peak_mem",
    "status", "notes", "machine", "commit",
]
TABICL_CHECKPOINT = "tabicl-classifier-v1-20250208.ckpt"
TABPFN_CHECKPOINT = "tabpfn-v2-classifier.ckpt"
N_ESTIMATORS = 32
TABPFN_MAX_TRAIN = 30_000
SMALL_DATASET_SEEDS = [0, 1, 2]
LARGE_DATASET_SEEDS = [0]


def git_commit():
    try:
        p = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return p.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


def script_sha256():
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except Exception:
        return "unavailable"


def machine_info():
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no_cuda"
    return f"{platform.node()}|{platform.machine()}|{gpu}"


def _as_2d(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"期望二维特征数组，实际 shape={a.shape}")
    return a


def load_talent_dataset(root: Path, name: str):
    """只用训练集建立特征列、类别特征映射和标签编码；缺失保留 NaN。"""
    folder = root / name
    if not folder.is_dir():
        raise FileNotFoundError(f"找不到数据集目录：{folder}")

    info_path = folder / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if "regression" in str(info.get("task_type", "")).lower():
            raise ValueError(f"{name} 是回归任务，不属于 E1 分类实验")

    raw_features, raw_labels = {}, {}
    for part in ("train", "val", "test"):
        y_path = folder / f"y_{part}.npy"
        if not y_path.exists():
            raise FileNotFoundError(f"缺少文件：{y_path}")
        y = np.asarray(np.load(y_path, allow_pickle=True)).reshape(-1)
        raw_labels[part] = y

        cols = {}
        n_path, c_path = folder / f"N_{part}.npy", folder / f"C_{part}.npy"
        if n_path.exists():
            n = _as_2d(np.load(n_path, allow_pickle=True))
            if len(n) != len(y):
                raise ValueError(f"{n_path.name} 与 y 行数不一致")
            for j in range(n.shape[1]):
                cols[f"n{j}"] = n[:, j]
        if c_path.exists():
            c = _as_2d(np.load(c_path, allow_pickle=True))
            if len(c) != len(y):
                raise ValueError(f"{c_path.name} 与 y 行数不一致")
            for j in range(c.shape[1]):
                cols[f"c{j}"] = c[:, j]
        raw_features[part] = pd.DataFrame(cols)

    train_columns = list(raw_features["train"].columns)
    if not train_columns:
        raise ValueError(f"{name} 没有可用特征列")
    for part in ("val", "test"):
        if list(raw_features[part].columns) != train_columns:
            raise ValueError(f"{name} 的 {part} 特征列与 train 不一致")

    xtr, xva, xte = (raw_features[p].copy() for p in ("train", "val", "test"))
    for col in train_columns:
        if col.startswith("c"):
            values = xtr[col].astype(object).where(pd.notna(xtr[col]), None)
            values = values.map(lambda v: None if v is None else str(v))
            categories = sorted({v for v in values if v is not None})
            mapping = {v: i for i, v in enumerate(categories)}
            for frame in (xtr, xva, xte):
                v = frame[col].astype(object).where(pd.notna(frame[col]), None)
                v = v.map(lambda z: None if z is None else str(z))
                frame[col] = v.map(mapping).astype(float)
        else:
            for frame in (xtr, xva, xte):
                frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)

    empty = [c for c in train_columns if xtr[c].isna().all()]
    if empty:
        print(f"  [提示] 根据训练集删除全缺失列：{empty}")
        xtr, xva, xte = (f.drop(columns=empty) for f in (xtr, xva, xte))
    if xtr.shape[1] == 0:
        raise ValueError(f"{name} 删除训练集全缺失列后没有可用特征")

    X_train, X_val, X_test = (
        f.to_numpy(dtype=np.float32) for f in (xtr, xva, xte)
    )
    ytr, yva, yte = (raw_labels[p].astype(str) for p in ("train", "val", "test"))
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(ytr)
    known = set(encoder.classes_)
    unseen_val, unseen_test = sorted(set(yva) - known), sorted(set(yte) - known)
    if unseen_val or unseen_test:
        raise ValueError(
            f"{name} 验证/测试集有训练集未出现的标签：val={unseen_val}, test={unseen_test}"
        )
    return (
        X_train, X_val, X_test,
        y_train, encoder.transform(yva), encoder.transform(yte),
    )


def make_model(model_name, seed, models_dir: Path):
    if model_name == "tabicl":
        from tabicl import TabICLClassifier
        ckpt = models_dir / TABICL_CHECKPOINT
        if not ckpt.is_file():
            raise FileNotFoundError(f"缺少 TabICL 权重：{ckpt}")
        return TabICLClassifier(
            n_estimators=N_ESTIMATORS,
            checkpoint_version=TABICL_CHECKPOINT,
            model_path=str(ckpt),
            allow_auto_download=False,
            device="cuda" if torch.cuda.is_available() else "cpu",
            random_state=seed,
        )
    if model_name == "tabpfn":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        ckpt = models_dir / TABPFN_CHECKPOINT
        if not ckpt.is_file():
            raise FileNotFoundError(f"缺少 TabPFNv2 权重：{ckpt}")
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V2,
            model_path=str(ckpt.resolve()),
            n_estimators=N_ESTIMATORS,
            device="cuda" if torch.cuda.is_available() else "cpu",
            random_state=seed,
            ignore_pretraining_limits=True,
        )
    raise ValueError(f"未知模型：{model_name}")


def run_single_fit_predict(model_name, seed, x_train, y_train, x_test, y_test,
                           models_dir: Path):
    model = make_model(model_name, seed, models_dir)
    x_fit, y_fit, note = x_train, y_train, ""
    if model_name == "tabpfn" and len(y_fit) > TABPFN_MAX_TRAIN:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y_fit), TABPFN_MAX_TRAIN, replace=False)
        x_fit, y_fit = x_fit[idx], y_fit[idx]
        note = f"TabPFNv2 train 随机子采样至 {TABPFN_MAX_TRAIN}，seed={seed}"

    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.fit(x_fit, y_fit)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        pred = np.asarray(model.predict(x_test)).reshape(-1).astype(int)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        acc = float(accuracy_score(y_test, pred))
        mem = (float(torch.cuda.max_memory_allocated() / (1024 ** 2))
               if torch.cuda.is_available() else float("nan"))
        return acc, t1 - t0, t2 - t1, mem, note
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _task_worker(conn, model_name, seed, x_train, y_train, x_test, y_test,
                 models_dir_str, timing):
    """子进程执行一个完整 run，父进程可在超时后终止它。"""
    try:
        models_dir = Path(models_dir_str)
        if timing:
            print("    预热运行（不计入结果）...", flush=True)
            run_single_fit_predict(
                model_name, seed, x_train, y_train, x_test, y_test, models_dir
            )
        accs, fits, preds, memories, notes = [], [], [], [], []
        for i in range(3 if timing else 1):
            print(f"    测量 {i + 1}/{3 if timing else 1} ...", flush=True)
            acc, fit_t, pred_t, mem, note = run_single_fit_predict(
                model_name, seed, x_train, y_train, x_test, y_test, models_dir
            )
            accs.append(acc)
            fits.append(fit_t)
            preds.append(pred_t)
            memories.append(mem)
            if note:
                notes.append(note)
        conn.send({
            "ok": True,
            "accuracy": round(float(np.median(accs)), 6),
            "fit_time": round(float(np.median(fits)), 4),
            "predict_time": round(float(np.median(preds)), 4),
            "peak_mem": (round(float(np.nanmedian(memories)), 1)
                         if np.any(np.isfinite(memories)) else ""),
            "extra_notes": sorted(set(notes)),
        })
    except BaseException as exc:
        message = f"{type(exc).__name__}: {exc}"
        low = message.lower()
        status = "OOM" if ("out of memory" in low or "outofmemory" in low) else "failed"
        try:
            conn.send({
                "ok": False, "status": status, "message": message[:1000],
                "traceback": traceback.format_exc()[-6000:],
            })
        except Exception:
            pass
    finally:
        conn.close()


def run_task_with_timeout(model_name, seed, x_train, y_train, x_test, y_test,
                          models_dir, timing, timeout_seconds):
    """spawn 独立进程运行一个 run；超时后终止并回收子进程。"""
    ctx = mp.get_context("spawn")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_task_worker,
        args=(send_conn, model_name, seed, x_train, y_train, x_test, y_test,
              str(models_dir.resolve()), timing),
    )
    start = time.monotonic()
    try:
        proc.start()
        send_conn.close()
        proc.join(timeout=timeout_seconds)
        elapsed = time.monotonic() - start

        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=15)
            if proc.is_alive() and hasattr(proc, "kill"):
                proc.kill()
                proc.join(timeout=5)
            if proc.is_alive():
                return {
                    "ok": False, "status": "failed",
                    "message": "超时后子进程仍未退出；请检查服务器进程状态",
                    "elapsed": round(time.monotonic() - start, 1),
                }
            return {
                "ok": False, "status": "timeout",
                "message": f"任务超过 {timeout_seconds} 秒，已终止并回收子进程",
                "elapsed": round(time.monotonic() - start, 1),
            }

        if recv_conn.poll(2):
            try:
                result = recv_conn.recv()
            except EOFError:
                result = {"ok": False, "status": "failed",
                          "message": f"子进程退出但未返回结果，exitcode={proc.exitcode}"}
        else:
            result = {"ok": False, "status": "failed",
                      "message": f"子进程未返回结果，exitcode={proc.exitcode}"}
        result["elapsed"] = round(time.monotonic() - start, 1)
        return result
    except Exception as exc:
        return {
            "ok": False, "status": "failed",
            "message": f"启动或监控子进程失败：{type(exc).__name__}: {exc}",
            "elapsed": round(time.monotonic() - start, 1),
        }
    finally:
        try:
            send_conn.close()
        except Exception:
            pass
        try:
            recv_conn.close()
        except Exception:
            pass
        if proc.pid is not None and proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive() and hasattr(proc, "kill"):
                proc.kill()
                proc.join(timeout=5)


def append_result(out_path: Path, row):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.exists()
    if not new_file:
        with out_path.open("r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != FIELDS:
            raise ValueError(
                f"结果文件表头与当前脚本不一致：{out_path}。请改用新的 --out 文件。"
            )
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def successful_run_ids(out_path: Path):
    """同一 run_id 有多条记录时，只以 CSV 中最后一条记录的状态为准。"""
    if not out_path.exists():
        return set()
    try:
        df = pd.read_csv(out_path)
        if not {"run_id", "status"}.issubset(df.columns):
            raise ValueError("缺少 run_id 或 status 字段")
        df = df.dropna(subset=["run_id"]).copy()
        df["run_id"] = df["run_id"].astype(str)
        df["status"] = df["status"].fillna("").astype(str)
        latest = df.drop_duplicates(subset=["run_id"], keep="last")
        return set(latest.loc[latest["status"].eq("success"), "run_id"])
    except Exception as exc:
        raise ValueError(f"无法读取已有结果文件 {out_path}: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(
        description="成员 B 的 E1 独立实验脚本：TabICL v1 + TabPFNv2"
    )
    parser.add_argument("--data-dir", default="data/benchmark_dataset")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=["tabicl", "tabpfn"],
                        default=["tabicl", "tabpfn"])
    parser.add_argument("--out", default="results/e1/E1_tab_models.csv")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timing", action="store_true",
                      help="正式计时：预热 1 次，再测 3 次取中位数")
    mode.add_argument("--smoke", action="store_true",
                      help="冒烟测试：每个数据集/模型只运行 seed=0")
    parser.add_argument("--small-timeout-seconds", type=int, default=3600,
                        help="小数据集（训练样本数≤10000）单任务超时秒数，默认3600（1小时）")
    parser.add_argument("--large-timeout-seconds", type=int, default=7200,
                        help="大数据集（训练样本数>10000）单任务超时秒数，默认7200（2小时）")
    parser.add_argument("--timeout-seconds", type=int, default=None,
                        help="兼容测试用：统一覆盖大小数据集超时秒数，例如1；正式实验通常不需要设置")
    parser.add_argument("--force", action="store_true",
                      help="不跳过 CSV 中已成功的 run_id，谨慎使用")
    parser.add_argument("--plan-only", action="store_true",
                      help="只读取各数据集训练样本数并列出计划 run_id，不运行模型")
    args = parser.parse_args()

    timeout_values = [
        args.small_timeout_seconds,
        args.large_timeout_seconds,
    ]
    if args.timeout_seconds is not None:
        timeout_values.append(args.timeout_seconds)
    if any(value <= 0 for value in timeout_values):
        parser.error("所有超时秒数必须为正整数")
    if not args.datasets:
        parser.error("至少指定一个数据集")
    unknown = [d for d in args.datasets if d not in DATASETS]
    if unknown:
        parser.error(f"不在 E1 清单中的数据集：{unknown}")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("--datasets 存在重复项")
    if len(set(args.models)) != len(args.models):
        parser.error("--models 存在重复项")

    root, models_dir, out_path = Path(args.data_dir), Path(args.models_dir), Path(args.out)
    if not root.is_dir():
        raise FileNotFoundError(f"数据目录不存在：{root.resolve()}")
    if not models_dir.is_dir():
        raise FileNotFoundError(f"模型目录不存在：{models_dir.resolve()}")

    if args.plan_only:
        planned = []
        for dataset in args.datasets:
            yfile = root / dataset / "y_train.npy"
            if not yfile.is_file():
                raise FileNotFoundError(f"计划检查缺少训练标签文件：{yfile}")
            n_train = len(np.load(yfile, allow_pickle=True).reshape(-1))
            seeds = ([0] if args.smoke else
                     (SMALL_DATASET_SEEDS if n_train <= 10_000
                      else LARGE_DATASET_SEEDS))
            timeout_for_dataset = (
                args.timeout_seconds if args.timeout_seconds is not None else
                (args.small_timeout_seconds if n_train <= 10_000
                 else args.large_timeout_seconds)
            )
            for model_name in args.models:
                for seed in seeds:
                    planned.append(f"{dataset}__{model_name}__seed{seed}")
            print(
                f"[计划] {dataset}: train={n_train}, "
                f"timeout={timeout_for_dataset}秒"
            )
        print(f"计划 run_id 数量：{len(planned)}")
        print(f"唯一 run_id 数量：{len(set(planned))}")
        for run_id in planned:
            print(run_id)
        if len(planned) != len(set(planned)):
            raise RuntimeError("计划中出现重复 run_id")
        return

    code_hash = script_sha256()
    print("=" * 70)
    print("E1 / Member B")
    print(f"数据目录：{root.resolve()}")
    print(f"模型目录：{models_dir.resolve()}")
    print(f"输出文件：{out_path.resolve()}")
    print(f"GPU：{torch.cuda.get_device_name(0) if torch.cuda.is_available() else '不可用，使用 CPU'}")
    print(f"正式计时：{args.timing}")
    if args.timeout_seconds is not None:
        print(f"单任务超时：统一 {args.timeout_seconds} 秒（命令行覆盖大小数据集默认值）")
    else:
        print(
            f"单任务超时：小数据集 {args.small_timeout_seconds} 秒；"
            f"大数据集 {args.large_timeout_seconds} 秒"
        )
    print(f"脚本 SHA256：{code_hash}")
    print("=" * 70)

    done = set() if args.force else successful_run_ids(out_path)
    machine, commit = machine_info(), git_commit()

    if args.datasets == DATASETS and set(args.models) == {"tabicl", "tabpfn"} and not args.smoke:
        print("完整 E1 计划：96 个 run_id；--timing 下每个 run 另含 1 次预热和 3 次测量。")

    for dataset in args.datasets:
        print(f"\n[数据集] {dataset}", flush=True)
        try:
            x_train, x_val, x_test, y_train, y_val, y_test = load_talent_dataset(root, dataset)
            n_train, n_features = len(y_train), x_train.shape[1]
            n_classes = len(np.unique(y_train))
            seeds = SMALL_DATASET_SEEDS if n_train <= 10_000 else LARGE_DATASET_SEEDS
            if args.smoke:
                seeds = [0]
            print(f"  train={n_train}, features={n_features}, classes={n_classes}, seeds={seeds}",
                  flush=True)
        except Exception as exc:
            print(f"  [数据加载失败] {type(exc).__name__}: {exc}", flush=True)
            try:
                yfile = root / dataset / "y_train.npy"
                n_failed = len(np.load(yfile, allow_pickle=True).reshape(-1))
                failed_seeds = ([0] if args.smoke else
                                (SMALL_DATASET_SEEDS if n_failed <= 10_000
                                 else LARGE_DATASET_SEEDS))
            except Exception:
                failed_seeds = [0]
            for model_name in args.models:
                for seed in failed_seeds:
                    row = {
                        "run_id": f"{dataset}__{model_name}__seed{seed}",
                        "dataset": dataset, "model": model_name, "seed": seed,
                        "n_train": "", "n_features": "", "n_classes": "",
                        "accuracy": "", "fit_time": "", "predict_time": "", "peak_mem": "",
                        "status": "failed",
                        "notes": f"数据加载失败：{type(exc).__name__}: {exc}; script_sha256={code_hash}",
                        "machine": machine, "commit": commit,
                    }
                    append_result(out_path, row)
            continue

        for model_name in args.models:
            for seed in seeds:
                run_id = f"{dataset}__{model_name}__seed{seed}"
                if run_id in done:
                    print(f"  [跳过已成功] {run_id}", flush=True)
                    continue

                print(f"  [运行] model={model_name}, seed={seed}", flush=True)
                timeout_for_task = (
                    args.timeout_seconds if args.timeout_seconds is not None else
                    (args.small_timeout_seconds if n_train <= 10_000
                     else args.large_timeout_seconds)
                )
                result = run_task_with_timeout(
                    model_name, seed, x_train, y_train, x_test, y_test,
                    models_dir, args.timing, timeout_for_task,
                )
                if result.get("ok"):
                    row = {
                        "run_id": run_id, "dataset": dataset, "model": model_name,
                        "seed": seed, "n_train": n_train, "n_features": n_features,
                        "n_classes": n_classes, "accuracy": result["accuracy"],
                        "fit_time": result["fit_time"], "predict_time": result["predict_time"],
                        "peak_mem": result["peak_mem"], "status": "success",
                        "notes": (
                            f"checkpoint={TABICL_CHECKPOINT if model_name == 'tabicl' else TABPFN_CHECKPOINT}; "
                            f"n_estimators={N_ESTIMATORS}; "
                            f"timing={'median of 3 (+1 warmup)' if args.timing else 'single run'}; "
                            f"timeout_seconds={timeout_for_task}; "
                            f"script_sha256={code_hash}; "
                            + "; ".join(result.get("extra_notes", []))
                        ),
                        "machine": machine, "commit": commit,
                    }
                    append_result(out_path, row)
                    done.add(run_id)
                    print(
                        f"    [成功] accuracy={row['accuracy']}, fit={row['fit_time']}s, "
                        f"predict={row['predict_time']}s, peak_mem={row['peak_mem']}MB, "
                        f"task_elapsed={result['elapsed']}s", flush=True,
                    )
                else:
                    status, message = result.get("status", "failed"), result.get("message", "未知错误")
                    row = {
                        "run_id": run_id, "dataset": dataset, "model": model_name,
                        "seed": seed, "n_train": n_train, "n_features": n_features,
                        "n_classes": n_classes, "accuracy": "", "fit_time": "",
                        "predict_time": "", "peak_mem": "", "status": status,
                        "notes": (
                            f"{message}; timeout_seconds={timeout_for_task}; "
                            f"task_elapsed={result.get('elapsed', '')}s; "
                            f"script_sha256={code_hash}"
                        )[:1000],
                        "machine": machine, "commit": commit,
                    }
                    append_result(out_path, row)
                    print(f"    [{status}] {message}", flush=True)
                    if result.get("traceback"):
                        print(result["traceback"], flush=True)

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    print("\n全部指定任务已处理。")
    print(f"结果文件：{out_path.resolve()}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
