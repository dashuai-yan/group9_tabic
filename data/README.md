# 数据与权重

原始数据、处理后的数据、模型权重都不进 git。本文件只记录获取方式与清单。

## TALENT

- 仓库：https://github.com/LAMDA-Tabular/TALENT
- E1 / E2 / E3 / E4 使用 TALENT 的表格分类数据集；E1 的 30 个数据集 OpenML ID 见 `protocol.md`
- 划分优先使用 TALENT 官方划分；若使用自定义划分，必须写入 `protocol.md` 并全组保持一致

## TabICL 权重

- 默认由 `tabicl` 自动下载到缓存，不入库；若手动指定 `model_path`，请放在仓库外并记录路径
- 版本（以官方 README 为准）：
  - v1（ICML 2025 论文）：`tabicl-classifier-v1-20250208.ckpt`
  - v1.1：`tabicl-classifier-v1.1-20250506.ckpt`
  - v2（当前默认）：`tabicl-classifier-v2-20260212.ckpt`

## TabPFNv2

- 确认安装的 `tabpfn` 加载的是 v2 权重，并把版本号写入 `requirements.txt`

## E5 外部数据集

- TALENT 之外的 6–8 个 OpenML 数据集清单与版本：待 D 补充
