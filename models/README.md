# 模型权重（不入库）

本目录用于存放本地权重；除本说明外，本目录内容被 `.gitignore` 忽略，不要提交权重文件。

## TabPFNv2 原始权重

- 来源：https://huggingface.co/Prior-Labs/TabPFN-v2-clf
- 文件：`tabpfn-v2-classifier.ckpt`（**原始 v2 权重**，不是 `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`）
- 放置：`models/tabpfn-v2-classifier.ckpt`
- 若 Hugging Face 访问慢，可走代理，或使用 `HF_ENDPOINT=https://hf-mirror.com`
- 下载后记录来源 revision 与文件 SHA-256（写入日志/协议）

## TabICL 权重

- TabICL v1 权重由 `tabicl` 自动下载缓存；如需手动固定，可放本目录并设置 `model_path`，但不要提交。
