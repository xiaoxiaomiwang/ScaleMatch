# 复现与发布说明

## 1. Git 中保留的制品

- 完整训练、预训练、评估、推理和数据构建代码；
- MBD 格式的小型 raw demo；
- demo 的 macro/meso/micro parquet cache、preprocessor 与 semantic sidecar；
- 五折 prototype specs、rules、thresholds、candidates 和 embeddings；
- 五折清理后的最佳 checkpoint、preprocessor 和结果；
- `artifacts/manifest.json` SHA-256 清单。

## 2. 不进入普通 Git 的制品

MBD-mini 原始数据约 5.3 GB，五折三尺度 cache 约 145 GB，完整 semantic sidecar 约 2.4 GB。它们超过普通 GitHub 仓库的合理容量，因此通过公开数据源下载并由代码确定性重建。

如需在两台服务器间直接复制已生成数据：

```bash
# 旧机器
python scripts/sync_large_artifacts.py export \
  --bundle-dir /external/scalematch_bundle \
  --items dataset cache semantic_cache checkpoints

# 新机器
python scripts/sync_large_artifacts.py restore \
  --bundle-dir /external/scalematch_bundle \
  --items dataset cache semantic_cache checkpoints
```

## 3. GitHub 上传前检查

```bash
python scripts/smoke_test.py
python scripts/build_manifest.py
python scripts/build_manifest.py --verify
git status --short
```

不要提交 `data/mbd`、`artifacts/cache`、训练输出、LLM offload 或 full semantic sidecar；`.gitignore` 已覆盖这些目录。

## 4. 路径约定

配置中的 `${PROJECT_ROOT}` 由 `utils/io.py` 自动解析为仓库根目录。环境变量仅用于可选的 LLM prototype regeneration：

- `QWEN3_14B_PATH`
- `QWEN3_EMBEDDING_PATH`

使用仓库内预生成原型进行正常训练和推理时，这两个变量可以为空。
