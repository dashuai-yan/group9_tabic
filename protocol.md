# 统一评测协议（Draft v0.4）

> 负责人：A。目标：开工后 2–3 天内冻结；冻结后只修 bug，任何接口变更走 PR 并通知全组。
> 最近更新：2026-12-24（补充 E4 数据清单与 v1/v1.1/v2 版本对比设置；E1 已缩减为 20 个，分层 7/7/6；>10K 仅 1 个 seed）
> 冻结日期：________ ／ commit：________ ／ tag：`v0.1-harness`

## 1. 环境与版本锁定

- 共享机器 / 计时机（GPU 型号）：________
- Python / PyTorch / CUDA：________
- `requirements.txt`：`tabpfn==10.5.0`；`tabicl==________`（以 `pip freeze` 结果为准）；其余依赖待补全
- TabPFNv2 原始权重：`models/tabpfn-v2-classifier.ckpt`（见第 4 节；不入库）

## 2. 数据集与数据位置

- 基准：TALENT 表格基准的分类子集（TabICL 论文使用其中 200 个）；仓库：https://github.com/LAMDA-Tabular/TALENT
- 数据版本：Hugging Face `LAMDA-Tabular/TALENT`，`benchmark_dataset.zip`，revision `7bd276bcb7f6b4c0998025855528bd76bd88f13d`，SHA-256 `9de7e892fa887b17cd83e51d1e57809ce73a614f9fa4c758274a2dcc57fb43a1`
- 本快照 `info.json` 标注 **101 个 binclass + 80 个 multiclass = 181 个分类任务**（另有 119 个 regression）；与论文所称 200 个分类存在快照/统计口径差异，报告须注明所用版本。
- 本地目录：`data/benchmark_dataset/<dataset_name>/`（已被 `.gitignore` 忽略，不入库）
  - 文件：`N_train.npy / N_val.npy / N_test.npy`、`C_train.npy / C_val.npy / C_test.npy`、`y_train.npy / y_val.npy / y_test.npy`、`info.json`
- 脚本接口：`--source talent --talent-dir data/benchmark_dataset`
  - 入口脚本由组员提交到 `scripts/`；A/B 可直接使用该脚本运行 E1（正式计时仍按第 5 节规则）
- E1 数据集清单（**20 个，7/7/6**；按最终版算力缩减方案由 30 降为 20）：

| # | 数据集 | OpenML ID | 样本数（train/val/test） | 特征数 | 类别数 | 分层（<1K / 1K–10K / >10K） |
|---|---|---|---|---|---|---|
| 1 | analcatdata_authorship | 458 | 537/135/169 | 69 | 4 | <1K |
| 2 | PizzaCutter3 | 1444 | 667/167/209 | 37 | 2 | <1K |
| 3 | qsar | 45077 | 675/169/211 | 40 | 2 | <1K |
| 4 | autoUniv-au7-1100 | 1552 | 704/176/220 | 12 | 5 | <1K |
| 5 | hill-valley | 1479 | 775/194/243 | 100 | 2 | <1K |
| 6 | baseball | 185 | 857/215/268 | 16 | 3 | <1K |
| 7 | pc4 | 1049 | 932/234/292 | 37 | 2 | <1K |
| 8 | pc3 | 1050 | 1000/250/313 | 37 | 2 | 1K–10K |
| 9 | mfeat-fourier | 14 | 1280/320/400 | 76 | 10 | 1K–10K |
| 10 | ozone-level-8hr | 1487 | 1621/406/507 | 72 | 2 | 1K–10K |
| 11 | led7 | 40678 | 2048/512/640 | 7 | 10 | 1K–10K |
| 12 | twonorm | 1507 | 4736/1184/1480 | 20 | 2 | 1K–10K |
| 13 | JapaneseVowels | 375 | 6374/1594/1993 | 14 | 9 | 1K–10K |
| 14 | pol | 44122 | 6452/1613/2017 | 26 | 2 | 1K–10K |
| 15 | compass | 44162 | 10652/2663/3329 | 17 | 2 | >10K |
| 16 | microaggregation2 | 41671 | 12800/3200/4000 | 20 | 5 | >10K |
| 17 | FOREX_audusd-hour-High | 41843 | 28048/7012/8765 | 10 | 2 | >10K |
| 18 | FOREX_audcad-hour-High | 41763 | 28048/7012/8765 | 10 | 2 | >10K |
| 19 | volkert | 41166 | 37318/9330/11662 | 180 | 10 | >10K |
| 20 | Cardiovascular-Disease-dataset | 45547 | 44800/11200/14000 | 11 | 2 | >10K |

> 选取口径：本快照 `info.json` 中 `task_type` 为 binclass/multiclass、`openml_id` 非空、`n_features≤500`、`n_classes≤10`；按 train 行数分层，依次抽 7 / 7 / 6 个；每层 4 个二分类 + 3 个多分类（>10K 层为 4 + 2），且 >10K 层至少含 2 个 >30K；固定随机种子 42 抽取，抽完冻结。
>
> 缩减说明：E1 由 30 个降为 20 个（按最终分工表的算力缩减方案，报告说明理由）；>10K 层保留 6 个。特征数/类别数上限用于兼容 TabPFNv2 的官方类别上限并控制算力。清单冻结后不改。

### E4 数据集清单（8 个：3 / 3 / 2）

E4 从 E1 的 20 个数据集中固定选取以下 8 个，不与 E3 的 vehicle / segment / churn 重复；E4 只做 TabICL 三个版本的对比，不跑 TabPFNv2 或树模型。

| # | 数据集 | OpenML ID | 样本数（train/val/test） | 特征数 | 类别数 | 分层（<1K / 1K–10K / >10K） |
|---|---|---|---|---|---|---|
| 1 | analcatdata_authorship | 458 | 537/135/169 | 69 | 4 | <1K |
| 2 | PizzaCutter3 | 1444 | 667/167/209 | 37 | 2 | <1K |
| 3 | qsar | 45077 | 675/169/211 | 40 | 2 | <1K |
| 4 | mfeat-fourier | 14 | 1280/320/400 | 76 | 10 | 1K–10K |
| 5 | led7 | 40678 | 2048/512/640 | 7 | 10 | 1K–10K |
| 6 | twonorm | 1507 | 4736/1184/1480 | 20 | 2 | 1K–10K |
| 7 | compass | 44162 | 10652/2663/3329 | 17 | 2 | >10K |
| 8 | microaggregation2 | 41671 | 12800/3200/4000 | 20 | 5 | >10K |

> E4 说明：8 个数据集均使用 seed 0/1/2 和 `n_estimators=32`，不采用 E1 的 seed 缩减；三版本各 8×3=24 次，合计 72 次。E4 的主指标为准确率，本实验不使用 `--timing`；若需正式耗时/显存，按第 5 节在计时机补测。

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

- seed（E1 缩减方案）：
  - `<10K` 的 14 个数据集（<1K 7 个 + 1K–10K 7 个）：TabICL / TabPFNv2 使用 seed 0/1/2；
  - `>10K` 的 6 个数据集：TabICL / TabPFNv2 只用 seed 0；
  - 每个基础模型 14×3 + 6×1 = 48 次；CatBoost / XGBoost 按原分工表每个数据集 1 个 seed（0），共 20 次/模型；
  - `run_baselines.py` 的 `--seeds` 为全局参数，E1 必须分两批运行：小 14 个 `--seeds 0 1 2`，大 6 个 `--seeds 0`；树模型 `--seeds 0` 跑全部 20 个。
- “原文”列取值来源：TabICL / TabPFNv2 取自 TabICL 论文附录；CatBoost / XGBoost 取自 TALENT 的调参结果。记录所用版本、表格或页码。

### E4 版本对比设置

- 三个 TabICL 权重：v1 = `tabicl-classifier-v1-20250208.ckpt`；v1.1 = `tabicl-classifier-v1.1-20250506.ckpt`；v2 = `tabicl-classifier-v2-20260212.ckpt`
- `n_estimators=32`；只用 train，不调参；8 个数据集均使用 seed 0/1/2；每个版本 24 次，三个版本合计 72 次。
- E4 主指标为准确率；本轮不使用 `--timing`，单次记录的耗时/显存仅作参考。正式耗时若需报告，按第 5 节在计时机补测。
- 运行命令按版本分三次执行，例如：

  ```powershell
  python scripts/run_baselines.py --source talent --talent-dir data/benchmark_dataset --datasets <E4 的 8 个数据集> --models tabicl --tabicl-ckpt v1 --seeds 0 1 2 --device gpu --exp E4 --out results/e4/E4_tabicl_versions.csv
  ```

  另两次把 `--tabicl-ckpt` 分别改为 `v1.1`、`v2`；三次写入同一 CSV，run_id 由脚本区分版本。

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
