# ScaleMatch · E1-C 按折迁移

本分支包含统计 Top-K 对照的源码与独有的 648 个加密输入。与 E9-50 共用的特征在 data/e950-inputs，已下载一次时直接复用。无需 Qwen。仅在获得数据授权的机器上安装。两种包使用同一份离线提供的 E950 密钥。分支不含密钥或明文数据。

下例仅接手事先约定的第 3、4 折。恢复这两折约需 32.22 GiB，含环境、共享数据和中间结果建议预留 60 GiB。原集群若已领取其中一折，将下面命令的折号改为剩余折。需要 Linux、Git LFS、GnuPG 2.2+、GNU tar、Bash 和 Python 3.10。

```bash
set -euo pipefail
KEY="$HOME/.private/E950-decryption.key"
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --single-branch -b experiments/e1 https://github.com/xiaoxiaomiwang/ScaleMatch.git E1
git -C E1 lfs pull
bash E1/unpack.sh "$KEY"
# 已解密共享数据并有 E950-data/compact 时，跳过下三行
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --single-branch -b data/e950-inputs https://github.com/xiaoxiaomiwang/ScaleMatch.git E950-data
git -C E950-data lfs pull
bash E950-data/unpack.sh "$KEY"
cd E1/suite
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
python -B restore.py --input ../../E950-data/compact --folds 3 4 --workers 3
python -B run.py check --folds 3 4
python -B run.py prepare --folds 3 4
# 在已获分配的 GPU 上运行。如果平台已设置可见卡，请直接沿用
CUDA_VISIBLE_DEVICES=0,1 python -B run.py run --folds 3 4
python -B run.py verify --folds 3 4
```

不要同时在两台独立服务器跑相同折。运行中断后使用原路径与原命令续跑。预测文件仅在授权机器间传递，切勿提交到公开仓库。详见解密后的 suite/README.md。
