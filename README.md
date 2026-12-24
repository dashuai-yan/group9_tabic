# 第9组 · TabICL 复现

《机器学习》期末大作业。论文：**TabICL: A Tabular Foundation Model for In-Context Learning on Large Data**（ICML 2025，PMLR 267）。

- 论文：https://arxiv.org/abs/2502.05564
- 官方代码：https://github.com/soda-inria/tabicl
- 组内最终分工与实验计划：[分工表.md](分工表.md)
- 提交：第 17 周周末；8 项材料打包为 `第9组_TabICL_成员姓名.zip`

## 仓库结构

| 路径 | 内容 | 负责人 |
|---|---|---|
| `分工表.md` | 最终分工与实验计划（附录 A） | 全组 |
| `protocol.md` | 统一评测协议（开工 2–3 天内冻结） | A |
| `requirements.txt` | 固定版本的依赖 | A |
| `harness/` | 数据加载、固定划分、计时、CSV 输出 | A |
| `scripts/` | 各实验入口脚本 | B / C / D |
| `results/` | 结果 CSV 与图（建议按 `e1/`…`e5/` 分目录） | 各实验负责人 |
| `data/` | 数据说明（TALENT 数据放 `data/benchmark_dataset/`，**不入库**） | 全组 |
| `models/` | 本地模型权重（`tabpfn-v2-classifier.ckpt`，**不入库**） | 全组 |
| `logs/` | 每人一份复现日志 | 每人 |
| `report/` | 报告章节与最终 PDF | A 统稿 |
| `slides/` | 汇报 PPT | C 排版 |

## 环境与运行

> 待 A 在共享环境/计时机冻结后补全本节。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install -r requirements.txt
```

复现时要锁定原文设置：TabICL 用 **v1 权重**（`tabicl-classifier-v1-20250208.ckpt`）和 `n_estimators=32`；TabPFNv2 用 `tabpfn==10.5.0`、`ModelVersion.V2`，并**显式加载原始权重** `models/tabpfn-v2-classifier.ckpt`（不是包默认的 fine-tuned 版本）；两者都只用训练集，TabPFNv2 在训练行 >30K 时子采样到 30K。TALENT 数据放 `data/benchmark_dataset/`，脚本参数 `--source talent --talent-dir data/benchmark_dataset`。详细规则见 [protocol.md](protocol.md)。

环境自检：`python scripts/smoke_test.py`（会依次跑 TabICL v1、TabPFN v2、CatBoost、XGBoost）。

## 实验与代码对应

| 实验 | 内容 | 负责人 | 脚本 / 结果 |
|---|---|---|---|
| E1 | TabICL vs TabPFNv2 vs CatBoost vs XGBoost，20 个 TALENT 数据集（缩减方案 7/7/6；<10K 3 seed，>10K 1 seed） | B（TabICL / TabPFNv2）+ D（树模型） | 待补 |
| E2 | 样本量扩展 | C | 待补 |
| E3 | 消融 | C | 待补 |
| E4 | 版本对比 v1 / v1.1 / v2，8 个 TALENT 数据集（3/3/2；n_estimators=32） | A | [结果 CSV](results/e4/E4_tabicl_versions.csv)；[分析](results/e4/E4_analysis.md)；[分析脚本](scripts/analyze_e4.py) |
| E5 | TALENT 外 6–8 个 OpenML 数据集 | D | 待补 |

## 协作流程

1. `main` 保持可运行、可复现；每个实验开 feature 分支，提交 PR 由 A 合并。
2. 每人用自己的 git 账号提交；commit 信息格式：`[B][E1] 添加 tabicl runner`。
3. 合并前先 `git pull origin main`，解决冲突后再提 PR。
4. 版本标签：D3 后打 `v0.1-harness`，最终打 `v1.0-final`。
5. 每周更新 `logs/<成员>_<姓名>.md`：日期、用时、问题、解决方法、对应 commit。
6. 不提交：原始/处理后的数据集、模型权重、`.venv`、缓存；结果 CSV / 图 / 报告 / PPT 可提交（单个文件建议 < 10 MB）。
7. 在共用计时机上代跑别人的实验时，日志中注明“代码 owner、commit、运行人”。

## 数据与权重

- TALENT 数据：`data/benchmark_dataset/`（不入库）
- TabPFNv2 原始权重：`models/tabpfn-v2-classifier.ckpt`（不入库；下载来源见 [models/README.md](models/README.md)）
- 获取方式、数据集清单与版本见 [data/README.md](data/README.md)。
