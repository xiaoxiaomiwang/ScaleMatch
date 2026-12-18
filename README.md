# ScaleMatch E9-50 与 E1-C 共享训练输入

本分支供有数据权限的服务器使用。5 折 MBD-mini 输入已加密。五折重复出现的用户月只存一份，另外保存每个 Parquet 的原始行序。解包后可恢复 1,092 个 Parquet 及 580 个候选、配置、掩码和校验文件，共约 145 GiB。恢复程序逐文件校验原件的 SHA-256。权重另外按原版本下载，两套 Qwen 权重占约 28.65 GiB。建议本地 SSD 至少有 220 GiB 空闲和 32 GiB 主存供解包，训练另按卡数分配 CPU 和内存。

| 目标 | 所需分支 | 运行方式 |
|---|---|---|
| E9-50 只生成原型 | [experiments/e950](https://github.com/xiaoxiaomiwang/ScaleMatch/tree/experiments/e950) | 20 份候选输入随代码提供。可跳过本数据包，按该分支说明运行 quick 和 quick-verify |
| E9-50 完整训练 | [experiments/e950](https://github.com/xiaoxiaomiwang/ScaleMatch/tree/experiments/e950) 和本分支 | 按下方命令恢复、运行和验收 |
| E1-C 统计 Top-K 对照 | [experiments/e1](https://github.com/xiaoxiaomiwang/ScaleMatch/tree/experiments/e1) 和本分支 | 按 E1 分支命令只还原所需折。额外 648 份输入在 E1 分支，约 272 MiB。无需 Qwen |

两个训练任务只需下载并解密本分支一次，复用同一份 `E950-data/compact`。切勿同时在独立服务器上运行相同任务的同一折。如果已配置 GitHub SSH，也可将下方仓库地址替换为 `git@github.com:xiaoxiaomiwang/ScaleMatch.git`。

## 目标机完整恢复

需要 Git LFS、Bash、GNU tar、GnuPG 2.2+ 和 Python 3.10。在相邻目录克隆两个分支。如果已克隆代码并装好环境，跳过对应命令。密钥从授权渠道单独发送，保存在仓库外，权限 600。

```bash
git clone --depth 1 --single-branch -b experiments/e950 https://github.com/xiaoxiaomiwang/ScaleMatch.git E950
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --single-branch -b data/e950-inputs https://github.com/xiaoxiaomiwang/ScaleMatch.git E950-data
git -C E950-data lfs pull
KEY="$HOME/.private/E950-decryption.key"
bash E950/unpack.sh "$KEY"
bash E950-data/unpack.sh "$KEY"
cd E950/suite
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r full/requirements-e950.txt
python -m pip check
bash job.sh doctor
bash job.sh restore ../../E950-data/compact
bash job.sh check
```

中断时在同一位置重跑对应步骤，已经正确恢复的特征分片会自动跳过。默认同时处理 3 个分片，内存紧张可使用 `RESTORE_WORKERS=1 bash job.sh restore ../../E950-data/compact`。默认输入为 suite/inputs，训练结果为 suite/outputs，两个目录权限应仅限研究团队。请勿公开任何密钥、明文数据或用户级预测。

## 运行

已有相同版本的模型时，设置 SM_E950_MODELS 指向含 Qwen3-14B 和 Qwen3-Embedding-0.6B 的绝对父目录。否则按原版本下载。

```bash
python -m pip install modelscope
bash job.sh fetch
bash job.sh models
```

以下示例使用独立分配的 4 张 A100。若调度系统已设置 CUDA_VISIBLE_DEVICES，省略 --gpus。只接手部分折时在 run 和 verify 两条命令中都加 --folds 3 4。已启动 quick 的折不要同时走本流程。确认本机未运行相同折后再启动。

```bash
bash job.sh run --gpus 0,1,2,3
bash job.sh verify
bash job.sh summarize
```

检查五折摘要见 outputs/e950_summary.csv 和 outputs/e950_paired.csv。完整协议、断点和接力说明见 E950/suite/README.md。
