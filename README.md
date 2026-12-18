# E3 预处理输入包

本分支提供经加密的 Synerise 预处理输入。数据包采用 Git LFS，解密文件通过独立的授权渠道取得。数据不含原始表格、Qwen 权重或训练检查点。解包后共有 56 个文件，9,269,479,785 字节，约 8.63 GiB。使用本分支和代码分支时应分别指定单一分支克隆。

## 在目标服务器获取

需要 Git、Git LFS、GnuPG 2.2+、GNU tar、zstd、Bash 和 Python 3.10。请预留 16 GiB 以上空间用于输入、Git LFS 和解密临时文件。训练输出需要另外预留空间。

```bash
git clone --depth 1 --single-branch -b experiments/e3 https://github.com/xiaoxiaomiwang/ScaleMatch.git ScaleMatch-E3
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --single-branch -b data/e3-inputs https://github.com/xiaoxiaomiwang/ScaleMatch.git ScaleMatch-E3-data
git -C ScaleMatch-E3-data lfs pull
bash ScaleMatch-E3-data/unpack.sh ScaleMatch-E3/inputs
cd ScaleMatch-E3
python3 tools/data.py verify
python3 run.py plan
```

脚本提示时输入 E3 密钥，输入内容不回显。也可以将本机安全保存的密钥文件路径作为第二个参数。不要把口令直接写到命令行或提交到仓库。下载中断时重跑 git lfs pull。脚本校验加密包，解密到临时目录，验证全部 56 项 SHA-256 后才写入目标目录。已有 synerise 目录只验证，绝不覆盖。

## 目录与检查

- inputs/synerise/cache 下 23 个文件，包括预处理特征、客户端顺序、标签及固定原型嵌入。
- inputs/synerise/ebes 下 1 个 Parquet 文件，供 CoLES 读取处理好的历史。
- inputs/synerise/seeds 下共 32 个文件，覆盖 42、43、44、45 四个种子各自的训练划分、原型分数及校验记录。

如果指定其他位置，将 SM_DATA 设为 synerise 的父目录。按照 [代码分支的说明](https://github.com/xiaoxiaomiwang/ScaleMatch/tree/experiments/e3) 安装环境后，执行 `python e3/tests/check_inputs.py` 验证四个种子。仅在有权使用数据的环境内解包和训练。
