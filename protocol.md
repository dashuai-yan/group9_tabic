# 统一评测协议（Draft v0.2）

> 负责人：A。目标：开工后 2–3 天内冻结；冻结后只修 bug，任何接口变更走 PR 并通知全组。
> 最近更新：2026-12-24（补充第 3 节预处理实现；2026-12-22 已补充 TALENT 数据路径、TabPFNv2 原始权重、树模型早停与采样规则）
> 冻结日期：________ ／ commit：________ ／ tag：`v0.1-harness`

## 1. 环境与版本锁定

- 共享机器 / 计时机（GPU 型号）：________
- Python / PyTorch / CUDA：________
- `requirements.txt`：`tabpfn==10.5.0`；`tabicl==________`（以 `pip freeze` 结果为准）；其余依赖待补全
- TabPFNv2 原始权重：`models/tabpfn-v2-classifier.ckpt`（见第 4 节；不入库）

## 2. 数据集与数据位置

- 基准：TALENT 表格基准的分类子集（TabICL 论文使用其中 200 个）；仓库：https://github.com/LAMDA-Tabular/TALENT
- 本地目录：`data/benchmark_dataset/<dataset_name>/`（已被 `.gitignore` 忽略，不入库）
  - 文件：`N_train.npy / N_val.npy / N_test.npy`、`C_train.npy / C_val.npy / C_test.npy`、`y_train.npy / y_val.npy / y_test.npy`、`info.json`
- 脚本接口：`--source talent --talent-dir data/benchmark_dataset`
  - 入口脚本由组员提交到 `scripts/`；A/B 可直接使用该脚本运行 E1（正式计时仍按第 5 节规则）
- E1 数据集清单（30 个，冻结前补齐）：

| # | 数据集 | OpenML ID | 样本数 | 特征数 | 类别数 | 分层（<1K / 1K–10K / >10K） |
|---|---|---|---|---|---|---|
| 1 |  |  |  |  |  |  |
| 2 |  |  |  |  |  |  |
| 3 |  |  |  |  |  |  |
| … |  |  |  |  |  |  |

> 筛选标准：TALENT 分类数据集；每层 10 个；确保类别数 ≥ 2、数据可得。清单冻结后不改。

## 3. 划分与预处理

- 使用 TALENT 官方 train / val / test 划分（`*_train.npy / *_val.npy / *_test.npy`）；test 只做最终评估，不参与训练、调参或早停。
- **TabICL / TabPFNv2**：只用 train 作为训练集/上下文，**不使用 val**，不调参。
- **CatBoost / XGBoost**：train 训练，val 早停，test 最终评估。
- 预处理（按 `scripts/run_baselines.py` 的实现冻结）：
  - **全缺失列**：所有模型统一删除整列都是缺失值的特征（例如 sick 的 TBG）；删除后同步从 `cat_cols` 中移除。
  - **TabICL / TabPFNv2**：类别特征转为整数编码，缺失值保留为 `NaN`，整体转为 `float32` 输入；其余使用模型内置预处理；不做额外标准化。
  - **CatBoost**：类别特征使用原生 `cat_features`；类别列缺失值转为字符串 `"nan"`（不能保留 NaN）。
  - **XGBoost**：类别特征使用 pandas `category` 类型，配合 `enable_categorical=True` 与 `tree_method="hist"`。
  - **数值特征**：缺失值保留为 `NaN`，不做填充；不额外标准化，由各模型内置机制处理。

## 4. 模型与超参

| 模型 | 关键设置 | 备注 |
|---|---|---|
| TabICL | `checkpoint_version="tabicl-classifier-v1-20250208.ckpt"`；`n_estimators=32` | 原文 v1 设置；只用 train；当前默认是 v2 权重 / 8 |
| TabPFNv2 | `tabpfn==10.5.0`；`ModelVersion.V2`；显式 `model_path="models/tabpfn-v2-classifier.ckpt"`；`n_estimators=32` | 必须用原始 v2 权重，不能用包默认的 `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`；只用 train；>30K 子采样（见第 7 节） |
| CatBoost | 默认参数；验证集早停 `early_stopping_rounds=50`，最多 `iterations=1000`；用 TALENT 官方 val 早停 | test 只做最终评估；“原文”列引用 TALENT 调参结果 |
| XGBoost | 默认参数；验证集早停 `early_stopping_rounds=50`，最多 `n_estimators=1000`；用 TALENT 官方 val 早停 | 同上 |

- seed：TabICL / TabPFNv2 使用 0 / 1 / 2，树模型使用 0（记录在结果 CSV 中）。
- “原文”列取值来源：TabICL / TabPFNv2 取自 TabICL 论文附录；CatBoost / XGBoost 取自 TALENT 的调参结果。记录所用版本、表格或页码。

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

## 7. 训练行数规则

- **TabPFNv2**：train 行数 >30K 时随机子采样到 30K；子采样规则与随机种子在脚本中固定并记录，val/test 不参与。
- **TabICL**：默认使用全部 train 行；如显存不足按官方 offload 规则并记录 `status`（若脚本另有上限，冻结前写入本文件）。
- **CatBoost / XGBoost**：使用全部 train 行。
- E2 的样本量扩展按第 2 节 n 值构造子集，测试集不变。

## 8. 冻结记录

- 冻结日期：
- commit：
- tag：
- 之后改动（日期 / 原因 / 影响范围 / 是否重跑）：
