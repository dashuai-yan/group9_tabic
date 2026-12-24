# 复现日志 · A（dashuai-yan）

第 9 组，分工 A（组长）。本日志由 A 授权 Codex 在本机执行与整理，关键实验方案与数据集清单由 A 确认。以下日期为操作日期，用时为按提交/运行记录估算的操作时间，不代表个人实际投入时长。

## 2026-12-21（仓库初始化与环境，约 3 小时）

* 工作：初始化第 9 组复现仓库骨架；搭建本地环境（Python 3.13.2、PyTorch 2.14.1+cu126、RTX 4060 Laptop 8GB）；安装 TabICL、TabPFNv2、CatBoost、XGBoost 等依赖。
* 问题与解决：
  * 机器上只有 Python 3.13，`py -3.12 -m venv` 找不到运行时 → 用 3.13.2 建 `.venv`。
  * 安装 PyTorch 时官方源较慢 → 使用国内镜像安装 cu126 版本；确认 CUDA 可用。
  * venv 内 `pip install` 会长时间挂起（100% CPU）→ 启用 `uv pip install --python <venv>`，后续包均用 uv 安装。
* 产出：仓库骨架、本地环境。
* commit：`f85aaa8`

## 2026-12-22（协议 v0.2 与 TabPFN 权重，约 2 小时）

* 工作：
  * 补充 protocol：TabPFNv2 原始权重、树模型早停、TALENT 数据路径和统一口径。
  * 下载并校验 TabPFNv2 原始权重 `models/tabpfn-v2-classifier.ckpt`，避免包默认的微调权重。
  * 做 TabICL / TabPFNv2 / CatBoost / XGBoost 的最小 smoke test。
  * 合并 D 的 E5 工作 PR #1，保持 main 可用。
* 问题与解决：
  * 新版 tabpfn 默认加载微调版 v2 权重 → 显式指定原始 `tabpfn-v2-classifier.ckpt`。
  * 缓存目录/权限和 Hugging Face 缓存路径不统一 → 固定 `HF_HOME`、`SKB_DATA_DIRECTORY`、`MPLCONFIGDIR` 等目录。
  * TabPFNv2 包默认 fine-tuned 权重容易与论文基线混淆 → 在协议和 README 中写明必须使用原始权重。
* 产出：协议、权重说明、smoke test。
* commit：`dc6b702`、`98465fb`

## 2026-12-23（环境收尾与协议合并，约 1 小时）

* 工作：固定本地缓存目录并复验数据加载与 smoke test；整理环境与权重说明；合并 `feat/a-protocol-v0.2`，形成可开工的 main。
* 问题与解决：依赖安装/缓存与系统用户目录权限冲突 → 将缓存固定到仓库 `data/` 下；Hugging Face 符号链接警告不影响加载，已记录。
* 产出：本地可复现环境、protocol 与 README 的 v0.2 版本。
* commit：`7cc2aa4`、`f85d22e`

## 2026-12-24（E1 清单与 E4 版本对比，操作时段约 16:47–23:34）

* 工作：
  * 合并 C 的 E2/E3 PR #4；按 D 的实现补充 protocol 第 3 节预处理（commit `5aec6de`）。
  * 修正 TALENT 解压目录：下载解压后多了一层 `data/data/<dataset>`，移动 300 个数据集到 `data/benchmark_dataset/`，抽查全部含 `y_train.npy`。
  * 检查 TALENT 快照：`info.json` 为 101 个 binclass + 80 个 multiclass = 181 个分类任务，另有 119 个 regression；与论文所称 200 个分类存在快照/统计口径差异。将快照 revision、SHA-256 和差异记录进 protocol，报告需注明。
  * 确定 E1 的 20 个数据集（7/7/6），加入“OpenML ID 非空、n_features≤500、n_classes≤10、<1K 与 1K–10K 层各 4 个二分类+3 个多分类、>10K 层 4 个二分类+2 个多分类、>10K 层至少 2 个 >30K、固定随机种子 42”的筛选口径；更新 README 与 data/README。
  * 确认 D 的 E1 树模型结果使用同一 20 个数据集、seed 0；CatBoost/XGBoost 共 40 次成功（CSV 中另保留此前 40 条 data 缺失失败记录）。
  * 确定 E4 的 8 个 TALENT 数据集（3/3/2）：analcatdata_authorship、PizzaCutter3、qsar、mfeat-fourier、led7、twonorm、compass、microaggregation2；写入 protocol。
  * 运行 E4 v1 / v1.1 / v2 三个 TabICL 版本：8 数据集 × 3 个 seed × 3 个版本 = 72 次，全部成功；E4 的协议确认、smoke 和全量集中在 23:05–23:32。代码使用 D 维护的 `scripts/run_baselines.py`，运行人：A 授权 Codex（本机 GPU，n_estimators=32，train only，不使用 `--timing`）。
  * 生成 E4 逐数据集汇总和分析；v1 / v1.1 / v2 总体平均准确率分别为 0.8457 / 0.8539 / 0.8562，v2 相对 v1.1 为 4 胜 4 负，不是一致提升。
* 问题与解决：
  * 解压结果多一层 `data/data` → 移动到协议要求的 `data/benchmark_dataset`，并删除多余目录。
  * 数据集数量与论文的 200 不一致 → 核对 `info.json` 与 `task_type`，在协议中记录当前快照实际为 181 个分类，并说明差异。
  * E4 v1.1/v2 首次运行加载权重时 fit 耗时异常（v2 约 435 秒）→ 首次 checkpoint 下载在 fit 计时内；缓存权重后全量运行的 fit 多在 0.5–0.8 秒（少数约 1.7 秒）。该次运行没有使用正式计时，耗时不作结论。
* 产出：
  * `protocol.md`（v0.3/v0.4）、`README.md`、`data/README.md`
  * `results/e4/E4_tabicl_versions.csv`、`results/e4/E4_summary.csv`、`results/e4/E4_analysis.md`
  * `scripts/analyze_e4.py`
* commit：`ca0c331`、`5aec6de`、`fec9769`、`a86213c`、`63290da`
