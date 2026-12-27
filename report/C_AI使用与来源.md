# 扩展实验 A 的 AI 使用说明与来源

余钦负责 E2 样本量实验、E3 集成与消融实验及小组汇报整合。ChatGPT Codex 协助查阅论文和核对模型接口，编写、调试并在本机运行实验脚本，汇总结果、绘图，起草报告与汇报材料，并按授权执行 Git 提交。汇报封面插图由 AI 生成，模型架构图引自原论文图 1。

实验沿用组内数据加载代码，在 TALENT 官方划分上运行 TabICL v1 公开权重。见[运行说明](../scripts/README_C.md)、[原始记录](../results/c_timed/)和[复现日志](../logs/C_余钦.md)。

## 论文与数据来源

编号沿用[小组参考文献](references.md)。

[1] QU J, HOLZMÜLLER D, VAROQUAUX G, et al. TabICL: A Tabular Foundation Model for In-Context Learning on Large Data[C]//Proceedings of the 42nd International Conference on Machine Learning. PMLR, 2025, 267: 50817–50847. [出版页](https://proceedings.mlr.press/v267/qu25d.html) 和 [正式 PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/qu25d/qu25d.pdf)。

- 论文第 3 页图 1 为架构图。第 4.1、4.2 节介绍合成数据和分阶段预训练。第 5.1 节说明 32 次集成、训练划分和关闭混合精度。第 5.3 节和图 9、10 为原文消融。附录 E 图 E.2 给出阶段排名。附录 H 第 26 页图 H.1(b) 对比单次预测，读取蓝色均值，依次为 0.00%、0.10%、0.44%、0.61%、0.72%、0.75%。附录 I 图 I.1(a) 是 171 个任务的准确率平均排名。
- [官方代码](https://github.com/soda-inria/tabicl)、[PyPI 固定版本](https://pypi.org/project/tabicl/2.2.1/) 和 [权重](https://huggingface.co/jingang/TabICL)。开关含义核对自安装包 tabicl/_sklearn/classifier.py 和 preprocessing.py 中的 Shuffler、EnsembleGenerator、PreprocessingPipeline。
- [7] 的数据由 [TALENT 团队](https://huggingface.co/datasets/LAMDA-Tabular/TALENT) 发布。下载修订号和文件校验值见 [运行说明](../scripts/README_C.md)。
