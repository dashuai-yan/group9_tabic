# D（LAO SEAVLONG）的 AI 使用范围与来源

## 可并入总报告的披露文字

在树模型基线（E1）和外部数据集实验（E5）中，本人使用 Claude（Anthropic）作为辅助工具，主要用于：查阅原论文和 TALENT 的基线设置；编写和修改实验脚本（run\_baselines.py、find\_e5\_candidates.py、plot\_e5.py）；根据本人提供的报错信息定位问题；起草报告提纲、参考文献初稿、附录模板、PPT 第 8–9 页和讲稿。

以下工作由本人完成：配置 conda、PyTorch（CUDA）和 git 环境；下载 TALENT 数据；在本人电脑（RTX 4050 Laptop GPU，6 GB）上运行全部实验，包括 E5 的 8 个数据集 × 4 个模型 × 3 个种子、E1 的 20 个数据集 × 2 个树模型，以及 madelon 上 TabICL 不同权重的对照；核对 E5 候选数据集是否与 TALENT 重复，并发现 car 与 TALENT 中的 car-evaluation 重复，据此替换；把每次运行的报错反馈给 AI 并验证修复后的结果；判断 TabICL v2 在本机无法运行（GPU 显存不足，CPU 运行导致过热关机）后停止尝试，改为交由共用机器补跑；与组员沟通 protocol 的预处理、status 取值和数据集缩减方案。

所有代码与结果均由本人使用自己的 GitHub 账号（SeavlongLao）提交，提交时间与复现日志对应。实验结果全部来自本机实际运行，未经人工修改；失败的运行也保留在结果 CSV 中。报告正文由本人在 AI 提纲的基础上撰写。

## 使用的模型、数据与代码来源

* TabICL：官方代码 https://github.com/soda-inria/tabicl ，tabicl==2.2.1，权重 `tabicl-classifier-v1-20250208.ckpt`（原论文版本），对照用 v1.1、v2 权重，均来自 https://huggingface.co/jingang/TabICL
* TabPFNv2：tabpfn==10.5.0，显式使用原始权重 `tabpfn-v2-classifier.ckpt`（包默认加载的是微调版 `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`，与原文不同）
* CatBoost、XGBoost：默认参数，验证集早停 50 轮，最多 1000 轮
* E1 数据：TALENT 基准（https://huggingface.co/datasets/LAMDA-Tabular/TALENT ），官方 train/val/test 划分
* E5 数据：OpenML-CC18 中不在 TALENT 内的 8 个数据集（OpenML ID 188、6332、40994、469、38、1485、1486、1590），64/16/20 分层划分
* 文献引用见 report/references.md

