# 交给 D 的 AI 使用范围与来源

## 可并入总报告的披露文字

在扩展实验 A 中，小组使用 ChatGPT Codex 辅助查阅论文、核对模型版本和接口、生成及调试实验脚本、在本机执行推理、整理原始记录和绘图，并辅助起草原文消融小节、实验分析、汇报版式和讲稿。封面为 AI 生成的示意插画，方法图取自原论文图 1。预测来自公开 TabICL v1 权重在 TALENT 官方划分上的实际运行。脚本复用组内已有加载函数，未重新预训练模型。当前稿件由 AI 辅助生成，个人复核、修改与试讲情况以本人后续记录为准。

Git 操作由余钦授权 Codex 在本人电脑上执行，使用余钦的 GitHub 账号提交分工 C 的文件。提交时间对应整理入库的时刻，实验运行时间和源文件摘要见复现日志。机器耗时不计作个人工时。

## 引文与文件

沿用仓库 report/references.md 的 [1] 和 [7]。章节中的 C1、C2 等是独立图表编号，合稿时统一编号。建议在 [1] 补全正式页码。

[1] QU J, HOLZMÜLLER D, VAROQUAUX G, et al. TabICL: A Tabular Foundation Model for In-Context Learning on Large Data[C]//Proceedings of the 42nd International Conference on Machine Learning. PMLR, 2025, 267: 50817–50847. [出版页](https://proceedings.mlr.press/v267/qu25d.html) 和 [正式 PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/qu25d/qu25d.pdf)。

- 论文第 3 页图 1 为架构图。第 4.1、4.2 节介绍合成数据和分阶段预训练。第 5.1 节说明 32 次集成、训练划分和关闭混合精度。第 5.3 节和图 9、10 为原文消融。附录 E 图 E.2 给出阶段排名。附录 H 第 26 页图 H.1(b) 对比单次预测，读取蓝色均值，依次为 0.00%、0.10%、0.44%、0.61%、0.72%、0.75%。附录 I 图 I.1(a) 是 171 个任务的准确率平均排名。
- [官方代码](https://github.com/soda-inria/tabicl)、[PyPI 固定版本](https://pypi.org/project/tabicl/2.2.1/) 和 [权重](https://huggingface.co/jingang/TabICL)。开关含义核对自安装包 tabicl/_sklearn/classifier.py 和 preprocessing.py 中的 Shuffler、EnsembleGenerator、PreprocessingPipeline。
- [7] 的数据由 [TALENT 团队](https://huggingface.co/datasets/LAMDA-Tabular/TALENT) 发布。下载修订号和文件校验值见 [运行说明](../scripts/README_C.md)。
- [组内加载器与 E5 数据](https://github.com/dashuai-yan/group9_tabic/tree/f85d22e) 来自 D。E5 只用于 PPT 协作示例，未将 D 的计算记为 C 的个人工作。
- 本人复核时建议从原始 E2.csv 手算 BNG(cmc) 256 行和 32768 行的三种子平均，从 E3.csv 核查关闭列置换后的 actual，再对照图 H.1(b) 区分相对百分比与百分点。
