# C 的 E2 / E3 运行说明

从小组仓库根目录执行。代码以第 9 组仓库 f85d22e 的 `scripts/run_baselines.py` 为共享加载器，复用 `load_talent` 和 `_to_numeric`，不需要安装其他模型。实验只调用 TabICL 官方预训练分类器。建议保留本机已有结果，在新目录复跑。

## 先复核汇报页

在仓库或交接包根目录用 Python 3.12 执行 `python scripts/verify_c.py`。它只读现成记录，使用 Python 标准库，无需 GPU 或下载模型。脚本逐条核对计时中位数，再从原始记录独立计算第 6–7 页的准确率、相对变化和配对差值，并与汇总表核对。输出中的 pp 表示百分点，最后一组括号中的数表示实际参与集成的成员数。完整计时版应显示 189 个配置、567 次正式测量。也可追加 `--dir results/c_local` 检查首轮单次记录。

## 配置

本次实测为 Windows 11、Python 3.12.16、RTX 4070 Laptop GPU 8 GiB、驱动 581.29、PyTorch 2.8.0+cu128、tabicl 2.2.1。精确版本见 requirements_c.txt。下列命令适合相同 CUDA 环境。在不同 GPU 上先按设备安装兼容的 PyTorch，并记录变更。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128
.\.venv\Scripts\python.exe -m pip install -r scripts/requirements_c.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/test_c.py
.\.venv\Scripts\python.exe scripts/prepare_c.py
```

已激活同一环境时可以直接使用 python。准备脚本只提取所需 5 个任务，检查官方文件 SHA-256，不覆盖内容不同的文件。网络受限时可使用 `python scripts/prepare_c.py --zip 本地压缩包路径 --weight 本地权重路径`。勿将数据或模型加入 Git。

|文件|来源|校验说明|
|---|---|---|
|benchmark_dataset.zip|[LAMDA-Tabular/TALENT](https://huggingface.co/datasets/LAMDA-Tabular/TALENT/tree/7bd276bcb7f6b4c0998025855528bd76bd88f13d)|9de7e892fa887b17cd83e51d1e57809ce73a614f9fa4c758274a2dcc57fb43a1|
|tabicl-classifier-v1-20250208.ckpt|[jingang/TabICL](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19)|04c5c1d261c1f782dc9b263990dcfa5152b1949ed8451ad16c010cdafbea07e0|

## 运行

```powershell
$env:PYTHONHASHSEED='0'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
.\.venv\Scripts\python.exe scripts/run_c.py --exp E3 E2 --source talent --talent-dir data/benchmark_dataset --timing --out results/c_rerun
.\.venv\Scripts\python.exe scripts/analyze_c.py --dir results/c_rerun
```

同一时间只运行一个 GPU 实验。Linux 使用相同的 Python 参数，在 shell 中 export 上述环境变量。首次验证可用 `python scripts/run_c.py --exp E3 --datasets vehicle --seeds 0 --out runs/c_check`。省略 `--timing` 表示各配置只测一次。不要把两种模式的 CSV 混在一起。仅在全组确认算力不足时可加 `--cap 16384`，本次没有降档。分析脚本对完整的 E2、E3 和所有 3 个种子做检查，不能把试跑子集当作全量输入。

- `--timing` 每个配置重新实例化模型，预热一次，独立测量三次，fit 包括加载本地权重、搬运和拟合预处理，不含首次下载。predict 面向整批原测试集。计时使用 perf_counter 和 CUDA 同步，显存每次重置，单位 MiB。原始 CSV 分别记录三个中位数。准确率保留第一次正式测量值，其余同种子重复用于计时，不当作独立种子。
- 运行后每个配置立即落盘，重跑同一命令跳过已有 success。OOM、timeout、failed 行保留，重跑可以追加同一 run_id。脚本识别抛出的 TimeoutError，未设主动杀进程时限。分析只取每个 run_id 最后一次成功记录。若代码、设备、计时模式或依赖改变，换输出目录。
- CSV 含协议的 15 列，notes 是 JSON。E 为设定集成次数，actual 为实际数，variant 为成员生成方式，test 为测试行数，subset 为训练索引摘要，data 为输入摘要。trials 每次保存 [拟合秒、预测秒、显存 MiB、准确率、实际成员数]。start/end 为机器本地时间戳。原始 commit 列 `f85d22e+worktree` 表示基于该版本及本地新增代码，代码哈希见 environment.json。本地工作区标记不代表个人提交记录。
- 首轮单次记录与重复计时记录分别保存在 c_local、c_timed。报告引用 c_timed。时间仅适用于本机，尚未与 E1 确认为同一张卡。共享机重跑结果应单独命名，替换报告和汇报中的设备、时间和显存。
- 本次使用混合精度以适应笔记本显存。论文第 5.1 节关闭混合精度。与其他环境复核时请同步记录该选项。自动卸载采用官方默认策略。

## 设计与指标

|任务|来源 ID|train / test|特征 / 类别|实验|
|---|---|---:|---:|---|
|vehicle|OpenML 54|540 / 170|18 / 4|E2、E3|
|segment|OpenML 36|1478 / 462|17 / 7|E2、E3|
|churn|OpenML 40701|3200 / 1000|20 / 2|E2、E3|
|dry_bean_dataset|UCI 602|8710 / 2723|16 / 7|E2|
|BNG(cmc)|OpenML 255|35388 / 11060|9 / 3|E2|

- E2 从每类随机排列中按占比逐档追加，保证每类至少一行、同一种子下各档嵌套。取 256 至 32768 的二次幂档，另加不足上限的完整训练集。固定权重与测试集，随机种子同时控制抽样和集成。3、4、5、7、8 个点乘 3 个种子，共 81 条。
- E3 在前三个任务使用原顺序的完整训练集。基础配置为 latin 列置换、shift 类别轮换、none 与 power 组合，扫描 1、2、4、8、16、32。再在 4、32 下依次设 `feat_shuffle_method="none"`、`class_shuffle_method="none"`、`norm_methods=["none"]`。每次只改一个参数，3 个任务 × 3 个种子 × 12 种配置，共 108 条。none 仍有内置标准化和异常值处理。
- 关闭列置换后，候选数上限为类别数乘以 2。按 vehicle、segment、churn 顺序，设为 32 时的实际值为 8、14、4，故另设 4 次等成员数对照。配置变动会改变抽取到的组合，结果反映整套配置的差异。
- E2 和 E3 的末端全训练集可能因行顺序、GPU 浮点运算等出现小差异，按各自实验内配对。不能跨实验拼出新的种子。三种子准确率取算术平均和样本标准差，时间和显存跨种子再取中位数。E3_ensemble 使用 9 个任务与种子组合等权计算准确率，整批预测时间取 9 项中位数。E3_ablation 中的变化为关闭值减相同任务、种子、E 的基线值，乘 100 得百分点。论文对照是 [(Acc(E) / Acc(1)) − 1] × 100% 的等权平均。

## 结果索引

- E2.csv、E3.csv、environment.json 为原始记录和环境。
- c_timed/E2_timing_check.csv 单独保存了 BNG(cmc) 在种子 2、32,768 行下的补测。原测第一轮有异常长的耗时，主分析仍按预定规则取中位数。复测沿用原脚本、原索引、原设置，在单独目录把同种子前七个规模点标记为已完成，运行器由此只执行末档。补测保留在单独文件中，未增加种子数。影响分析见 [复现日志](../logs/C_余钦.md)。
- E2_summary.csv、E3_summary.csv 为逐配置汇总。E3_ensemble.csv 对照[原文附录 H 图 H.1(b)](https://proceedings.mlr.press/v267/qu25d.html)的蓝色均值。E3_ablation.csv 为逐任务配对消融。
- E2_accuracy、E2_predict、E2_memory、E3_tradeoff、E3_paper 五张 PNG 分别对应准确率、预测时间、显存、精度与时间权衡、与论文相对增幅对照。
