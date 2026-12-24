# 数据与权重

原始数据、处理后的数据、模型权重都不进 git。本文件只记录获取方式与清单。

## TALENT

- 仓库：https://github.com/LAMDA-Tabular/TALENT
- 本地目录：`data/benchmark_dataset/<dataset_name>/`（整个目录被 `.gitignore` 忽略，不入库）
- 每个数据集通常包含：`N_train/val/test.npy`、`C_train/val/test.npy`、`y_train/val/test.npy`、`info.json`
- 脚本参数：`--source talent --talent-dir data/benchmark_dataset`
- E1 的 20 个数据集清单（缩减方案，7/7/6）见 `protocol.md`；划分使用 TALENT 官方 train / val / test
- 评测规则：TabICL / TabPFNv2 只用 train；CatBoost / XGBoost 用 train 训练、val 早停，test 只做最终评估

## TabICL 权重

- 默认由 `tabicl` 自动下载到缓存，不入库；若手动指定 `model_path`，请放在仓库外或 `models/`（不入库）并记录路径
- 版本（以官方 README 为准）：
  - v1（ICML 2025 论文）：`tabicl-classifier-v1-20250208.ckpt`
  - v1.1：`tabicl-classifier-v1.1-20250506.ckpt`
  - v2（当前默认）：`tabicl-classifier-v2-20260212.ckpt`

## TabPFNv2

- 包版本：`tabpfn==10.5.0`；模型版本：`ModelVersion.V2`
- **必须显式使用原始 v2 权重 `tabpfn-v2-classifier.ckpt`**；新版包默认的 `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt` 是微调版，不是论文基线
- 权重来源：https://huggingface.co/Prior-Labs/TabPFN-v2-clf
- 建议存放：`models/tabpfn-v2-classifier.ckpt`（不入库；可设置环境变量 `TABPFN_V2_CKPT` 指向它）
- 设置：`n_estimators=32`；只用训练集；train 行数 >30K 时子采样到 30K

## E5 外部数据集

- TALENT 之外的 6–8 个 OpenML 数据集清单与版本：待 D 补充
