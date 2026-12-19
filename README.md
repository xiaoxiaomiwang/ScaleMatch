# ScaleMatch 7501 · E8 和 E5 外机运行包

本分支 **experiments/e58** 包含两套实验的加密源码、恢复程序、环境清单、多卡 worker、配对汇总、20 份 E8 权重与原预测。E5 默认从头训练完整组和去长期参照组，五折共 10 个任务。E8 默认四组五折共 20 个任务，原序和三种置换使用相同权重。E5 还可扩为四组五折。无需 Qwen，不会向 Slurm 提交作业。

数据与代码仅供有权限的研究成员使用。需单独取得与先前 E1、E9-50 相同的 E950-decryption.key。密钥留在仓库之外，权限设为 600。请在可信的 Linux 服务器使用 Git、Git LFS、Bash、GnuPG 2.2+、GNU tar 和 Python 3.10。首次运行从两个已固定版本的分支恢复 [共享输入](https://github.com/xiaoxiaomiwang/ScaleMatch/tree/data/e950-inputs) 和 [规则与预处理文件](https://github.com/xiaoxiaomiwang/ScaleMatch/tree/experiments/e1)，总下载约 3.56 GiB，加上 Python 依赖另计。完整输入恢复约 81 GiB，建议至少 120 GiB 空闲。只做 E8 恢复约 17 GiB，建议至少 45 GiB 空闲。四卡并发建议 40 核 CPU、256 GiB 内存和足够共享内存。

## 从 GitHub 安装

```bash
set -euo pipefail
umask 077
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --single-branch -b experiments/e58 https://github.com/xiaoxiaomiwang/ScaleMatch.git ScaleMatch-E58
cd ScaleMatch-E58
KEY="$HOME/.private/E950-decryption.key"
bash setup.sh "$KEY" code
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r suite/requirements.txt
python -m pip check
bash setup.sh "$KEY" both
cd suite
python -B run.py plan
python -B run.py check --folds 0
```

## 四张已分配的卡

```bash
python -B run.py run --gpus 0,1,2,3
python -B run.py verify
```

如果平台已设置 CUDA_VISIBLE_DEVICES，直接用 `python -B run.py run`。运行中在另一终端用 `python -B run.py status` 查看完成数。正式执行完成后，汇总位于 suite/outputs/tables。中断时用相同命令重启，已完成任务将跳过。E5 可从已保存的训练轮次恢复。扩展 E5 时执行 `python -B run.py run --groups e5 --factorial --gpus 0,1,2,3`，已完成的主对照可复用。

## 单做一组或复用已有输入

- **只做 E8**。安装流程中的 both 换成 e8，后续 plan、check、run、verify 都加 `--groups e8`。只做 E5 时对应改为 e5。E5 不要求下载 E8 权重。
- **已有旧包**。恢复前把 SM_COMPACT 设为已解出的 E950-data/compact 绝对路径，把 SM_EXTRA 设为已解出的 E1/suite/inputs 绝对路径，可分别省去相应下载。若已有完整五折 E1 特征，设置 SM_DATA 指向该 inputs 目录，并以 `SM_USE_EXISTING=1 bash setup.sh "$KEY" both` 直接逐文件核对及补入 E8 权重。SM_DATA 需有写权限。未指定时默认 suite/inputs。
- 下载中断时从原目录重跑 setup.sh。若使用 GitHub SSH，可设置 `export SM_REPO=git@github.com:xiaoxiaomiwang/ScaleMatch.git` 并在首次克隆也使用该地址。GitHub 网页压缩包可能只含 Git LFS 指针，请使用 Git 克隆。
- 详细对照、任务拆分、各项数据验证和结果解释见解密后的 suite/README.md、suite/e5/README.md 及 suite/e8/README.md。训练数据、预测和密钥不随结果公开。
