\## 2026-12-21（用时约 5 小时）

\- 工作：配置 git/conda 环境；查原文基线设置（树模型结果取自 TALENT，调参 100 步）；下载 TALENT 数据；筛选并确定 E5 的 8 个数据集；编写 run\_baselines.py，跑完 E5 树模型和 TabICL

\- 问题与解决：

&#x20; - pandas 3 中 astype(str) 保留 NaN → CatBoost 报错，改为显式替换缺失值

&#x20; - sick 的 TBG 列全缺失 → XGBoost 报错，自动删除全缺失列

&#x20; - TabICL 权重名应为 tabicl-classifier-v1-20250208.ckpt

&#x20; - 新版 tabpfn 默认是微调版 v2 权重，改为原始 tabpfn-v2-classifier.ckpt

&#x20; - 6GB 显存跑 TabPFNv2 大数据集 OOM，且会连带后续运行失败 → GPU 模型改为子进程隔离运行

\- 产出：scripts/find\_e5\_candidates.py、scripts/run\_baselines.py、results/e5/\*.csv

\- commit：423d2a9, 9055739, a7ba088, 9e58208（提交后用 git log --oneline 填）

