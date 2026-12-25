# 复现日志 · A（dashuai_yan）

第 9 组，分工 A（组长）。本日志由 dashuai_yan 授权 Codex 在本机执行与整理，仅记录 A 的 E4 版本对比实验。

## 2026-12-24（E4：TabICL v1 / v1.1 / v2，操作时段 23:05–23:32，约 27 分钟）

* 工作：
  * 确定 E4 的 8 个 TALENT 数据集（<1K / 1K–10K / >10K 为 3/3/2）：analcatdata_authorship、PizzaCutter3、qsar、mfeat-fourier、led7、twonorm、compass、microaggregation2。
  * 固定 E4 设置：TabICL v1 / v1.1 / v2 三个权重，`n_estimators=32`，只用训练集，8 个数据集 × 3 个 seed × 3 个版本 = 72 次运行；主指标为准确率，不使用 `--timing`。
  * 完成 v1.1 / v2 的 smoke test，并跑完全量 E4；72 次运行全部成功。运行脚本为 `scripts/run_baselines.py`，运行人：A 授权 Codex（本机 GPU）。
  * 汇总结果：v1 / v1.1 / v2 总体平均准确率分别为 0.8457 / 0.8539 / 0.8562；v2 相对 v1.1 为 4 胜 4 负，不是一致提升。
* 问题与解决：
  * v1.1 / v2 首次运行加载权重时 fit 耗时异常（v2 约 435 秒）→ 首次 checkpoint 下载在 fit 计时内；缓存权重后全量运行的 fit 多在 0.5–0.8 秒（少数约 1.7 秒）。本次不使用正式计时，耗时不作结论。
* 产出：
  * `results/e4/E4_tabicl_versions.csv`（72 条原始结果）
  * `results/e4/E4_summary.csv`（逐数据集汇总）
  * `results/e4/E4_analysis.md`（版本差异分析）
  * `scripts/analyze_e4.py`（汇总脚本）
* commit：`a86213c`、`63290da`
