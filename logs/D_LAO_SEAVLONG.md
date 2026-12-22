# 复现日志 · D（LAO SEAVLONG）

## 2026-12-21（用时约 5 小时）

* 工作：配置 git / conda 环境；查原文基线设置（树模型结果取自 TALENT，调参 100 步）；下载 TALENT 数据；筛选并确定 E5 的 8 个数据集；编写 run\_baselines.py，跑完 E5 的树模型和 TabICL
* 问题与解决：

  * pandas 3 中 astype(str) 会保留 NaN，导致 CatBoost 报错 → 改为显式把缺失值替换成字符串
  * sick 的 TBG 列全为缺失值，导致 XGBoost 报错 → 自动删除全缺失列
  * TabICL v1 权重名应为 tabicl-classifier-v1-20250208.ckpt
  * 新版 tabpfn 默认加载的是微调版 v2 权重 → 改为原始的 tabpfn-v2-classifier.ckpt
  * 6GB 显存跑 TabPFNv2 大数据集时 OOM，而且会连带后续运行失败 → GPU 模型改为在子进程中隔离运行
* 产出：scripts/find\_e5\_candidates.py、scripts/run\_baselines.py、results/e5/E5\_baselines.csv、results/e5/e5\_candidates.csv

## 2026-12-22（用时约 1 小时）

* 工作：克隆组内仓库，建立 feat/D-E5 分支；整理并提交脚本、E5 结果和日志；发起 PR
* 问题与解决：第一次提交时 e5\_candidates.csv 的路径写错，没有提交上 → 补交
* 产出：PR \[D]\[E5] 基线脚本与 E5 结果
* commit：423d2a9, 9055739, a7ba088, 9e58208, 2dd9a88, 31a8436

