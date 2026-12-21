# 统一评测协议（Draft）

> 负责人：A。目标：开工后 2–3 天内冻结；冻结后只修 bug，任何接口变更走 PR 并通知全组。
> 冻结日期：________ ／ commit：________ ／ tag：`v0.1-harness`

## 1. 环境与版本锁定

- 共享机器 / 计时机（GPU 型号）：
- Python / PyTorch / CUDA：
- `requirements.txt`：`tabicl==____`、`tabpfn==____`、`catboost==____`、`xgboost==____` 等

## 2. 数据集清单（E1，30 个）

| # | 数据集 | OpenML ID | 样本数 | 特征数 | 类别数 | 分层（<1K / 1K–10K / >10K） |
|---|---|---|---|---|---|---|
| 1 |  |  |  |  |  |  |
| 2 |  |  |  |  |  |  |
| 3 |  |  |  |  |  |  |
| … |  |  |  |  |  |  |

> 筛选标准：TALENT 分类数据集；每层 10 个；确保类别数 ≥ 2、数据可得。清单冻结后不改。

## 3. 划分与预处理

- train / test 划分（优先 TALENT 官方划分）：
- 缺失值、类别特征处理：
- 是否标准化：
- 各模型是否使用自身内置预处理：

## 4. 模型与超参

| 模型 | 关键设置 | 备注 |
|---|---|---|
| TabICL | `checkpoint_version="tabicl-classifier-v1-20250208.ckpt"`；`n_estimators=32` | 原文 v1 设置；当前默认是 v2 权重 / 8 |
| TabPFNv2 | 包与权重版本： |  |
| CatBoost |  |  |
| XGBoost |  |  |

## 5. 计时与显存规则

- 同一台计时机、同一张卡；GPU 独占（一次只跑一个任务）
- 预热 1 次 + 测 3 次，取中位数
- 记录：`fit_time`、`predict_time`、`peak_mem`（`torch.cuda.max_memory_allocated()` 或 `nvidia-smi`）
- 记录 GPU 型号、驱动、CUDA/PyTorch、CPU / 内存
- 与原文比较只做本机内相对比较，并注明硬件差异

## 6. 结果 CSV 字段

`run_id, dataset, model, seed, n_train, n_features, n_classes, accuracy, fit_time, predict_time, peak_mem, status, notes, machine, commit`

- `status`：success / OOM / timeout / failed
- 不删行；失败也要记录

## 7. 大表（>10K）上 TabPFNv2 的处理

- 预先规定：截断 / 子采样 / 超时阈值 / 记为失败
- 在报告中如实说明

## 8. 冻结记录

- 冻结日期：
- commit：
- tag：
- 之后改动（日期 / 原因 / 影响范围 / 是否重跑）：
