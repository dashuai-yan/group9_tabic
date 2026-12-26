# 复现日志 · D（LAO SEAVLONG）

## 2026-12-21（用时约 5 小时）

* 工作：配置 git / conda 环境；查原文基线设置（树模型结果取自 TALENT，调参 100 步）；下载 TALENT 数据；筛选并确定 E5 的 8 个数据集；编写 run_baselines.py，跑完 E5 的树模型和 TabICL
* 问题与解决：
  * pandas 3 中 astype(str) 会保留 NaN，导致 CatBoost 报错 → 改为显式把缺失值替换成字符串
  * sick 的 TBG 列全为缺失值，导致 XGBoost 报错 → 自动删除全缺失列
  * TabICL v1 权重名应为 tabicl-classifier-v1-20250208.ckpt
  * 新版 tabpfn 默认加载的是微调版 v2 权重 → 改为原始的 tabpfn-v2-classifier.ckpt
  * 6GB 显存跑 TabPFNv2 大数据集时 OOM，而且会连带后续运行失败 → GPU 模型改为在子进程中隔离运行
* 产出：scripts/find_e5_candidates.py、scripts/run_baselines.py、results/e5/E5_baselines.csv、results/e5/e5_candidates.csv

## 2026-12-22（用时约 1 小时）

* 工作：
  * 克隆组内仓库，建立 feat/D-E5 分支，提交脚本、E5 结果和日志，发起 PR #1
  * run_baselines.py 增加 --tabicl-ckpt 参数，可切换 TabICL v1 / v1.1 / v2 权重
  * 编写 plot_e5.py，生成 E5 汇总表和分组柱状图
  * 在 madelon 上做 TabICL 版本对照：v1 = 0.596 ± 0.020，v1.1 = 0.631 ± 0.012（TabPFNv2 = 0.892）
  * 整理参考文献初稿和附录 A/B/C 模板
* 问题与解决：
  * 第一次提交时 e5_candidates.csv 路径写错，没有提交上 → 补交
  * 在 main 分支上复制了新文件，切换分支时冲突 → 先移走文件，切回 feat/D-E5 再放回
  * TabICL v2 在 madelon 上 GPU 显存不足；改用 CPU 运行时笔记本过热自动关机 → v2 留待共用机器 / E4 补跑
* 产出：scripts/plot_e5.py、results/e5/e5_accuracy.png、results/e5/E5_tabicl_versions.csv、report/references.md、report/appendix_templates.md
* commit：423d2a9, 9055739, a7ba088, 9e58208, 2dd9a88, 31a8436, b61bb73, 58f7cb2, bbfede1, d1bdcd1, a4382cd, 657db62

## 2026-12-23（用时约 1 小时）

* 工作：
  * 发起并合并 PR #2（权重切换、E5 作图、madelon 版本对照、参考文献与附录模板）
  * 按 protocol v0.2 修改 run_baselines.py：status 改为 success / OOM / timeout / failed（旧结果中的 ok 仍视为成功）；新增 --timeout 和 --tabpfn-path 参数；plot_e5.py 同步兼容
  * 向组长提供 protocol 第 3 节预处理的实现说明
  * 发起并合并 PR #3
* 问题与解决：脚本的 status 取值与 protocol 不一致 → 统一为 protocol 规定的四种取值，兼容旧 CSV，无需重跑
* 产出：scripts/run_baselines.py、scripts/plot_e5.py（更新）
* commit：02031c8, 8e38fe4

## 2026-12-24（用时约 1.5 小时）

* 工作：按 protocol 冻结的 E1 清单（20 个 TALENT 数据集，7/7/6），跑完 CatBoost / XGBoost（seed 0），40 次运行全部成功；发起并合并 PR #5
* 问题与解决：
  * 第一次运行用了默认路径 data\benchmark_dataset，本地没有该目录，40 次全部 failed → 改用本地 ml_project\benchmark_dataset（与 protocol 的 data/benchmark_dataset 是同一份 TALENT 数据）重跑成功；失败记录保留在 CSV 中
* 观察（供 E1 差异分析使用）：
  * hill-valley 上两个树模型只有 0.51–0.54，接近随机猜测
  * autoUniv-au7-1100 上只有 0.34–0.36（5 类）
  * CatBoost 在 JapaneseVowels、compass、两个 FOREX、volkert 上跑满 1000 轮仍未早停，说明默认轮数上限偏低，是与原文调参结果存在差距的原因之一
  * volkert 上 CatBoost 训练 373 秒，XGBoost 18 秒
* 产出：results/e1/E1_trees.csv
* 当晚补充：
  * 发起并合并 PR #6（补充 12-23、12-24 日志）和 PR #7（D 的 AI 使用与来源说明）
  * 本机 6 GB 显存跑不了 TabPFNv2 在 nomao、adult 上的实验和 TabICL v2 在 madelon 上的实验，组内也没有共用机器 → 决定用个人 Kaggle 账号的免费 GPU（Tesla T4，16 GB）补跑，不花钱，也不占用组员机器
  * run_baselines.py 新增 --tabpfn-max-train（显存不足时的备选），plot_e5.py 支持合并多个结果文件；编写 Kaggle notebook，安装与本机相同版本的 tabicl==2.2.1、tabpfn==10.5.0，直接调用 run_baselines.py，保证设置一致；发起并合并 PR #8
* commit：6332128, 4e015f7, 62ac964, b6a3265

## 2026-12-25（用时约 1 小时）

* 工作：
  * Kaggle 补跑完成，全部成功：TabPFNv2 在 nomao 上为 96.1%、adult 上为 86.1%；TabICL v2 在 madelon 上为 91.1 ± 0.7%（v1 只有 59.6%），E5 四个模型结果齐全
  * 发起并合并 PR #9（results/e5/E5_tabpfn_kaggle.csv、E5_tabicl_versions_kaggle.csv，并重新生成 e5_accuracy.png）
* 问题与解决：担心换机器后结果不可比 → 只比较准确率，耗时不跨机器比较；TabPFNv2 仍使用原始 v2 权重，训练集超过 3 万时同样子采样到 3 万
* 产出：results/e5/E5_tabpfn_kaggle.csv、results/e5/E5_tabicl_versions_kaggle.csv、results/e5/e5_accuracy.png
* commit：cfcbb5a

## 2026-12-26（用时约 4 小时）

* 工作：
  * 把 B 的 TabICL、TabPFNv2 结果与我的树模型结果合并，计算 E1 四个模型的平均排名：大数据集上 TabICL 平均排名 1.33，6 个数据集全部胜过默认参数的树模型
  * 按 C 的模板完成 PPT 第 8–9 页（扩展实验 B、算力与结论）和讲稿，已发到群里
  * 完成报告中 D 负责的第 2 节（相关工作与创新点）、第 5 节（扩展实验 B）、第 6 节（讨论与局限）正文，核对表中数字与 CSV 一致；发起并合并 PR #10–#12
* 问题与解决：
  * 6.3 节中 CatBoost 跑满轮数的数据集个数写错 → 按 E1_trees.csv 的 best_round 核对，改为 5 个（JapaneseVowels、compass、两个 FOREX、volkert）
  * E5 的两个大数据集上 TabICL 低于默认参数的树模型，与原文结论不同 → 如实报告，在讨论部分分析可能原因（类别特征较多、只有 2 个大数据集）
* 产出：PPT 第 8–9 页、report/D_正文_相关工作_扩展实验B_讨论.md
* commit：a5ce768, 4f29987, 3e5053c
