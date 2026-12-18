# ScaleMatch E3 独立运行包

含 3 种模型、4 个随机种子，共 12 个训练任务。完整设计见 [E3 说明](docs/E3.md)。不需要 Qwen 权重，不含用户数据。输入共 56 个文件、8.63 GiB。仅在获授权的服务器间同步。

## 从 GitHub 获取本分支

```bash
git clone --depth 1 --single-branch --branch experiments/e3 https://github.com/xiaoxiaomiwang/ScaleMatch.git ScaleMatch-E3
cd ScaleMatch-E3
python3 run.py plan
```

最后一条命令可在下载后用 Python 3.10 直接查看 12 个任务，不需要数据或显卡。此分支只提供实验代码与输入清单。

## 安装

在 Linux 的 ScaleMatch-E3 目录运行。以下示例与原机的 Python 3.10 和 PyTorch 2.5.1+cu121 对应。已安装兼容的 GPU 版 PyTorch 时可跳过第二条安装命令。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python run.py plan
```

## 从 GitHub 取回 56 个预处理文件

先安装 Git LFS、GnuPG 2.2+ 和 zstd。数据在[单独的加密分支](https://github.com/xiaoxiaomiwang/ScaleMatch/tree/data/e3-inputs)，不需要访问源服务器。首次运行需预留约 16 GiB 可用空间，训练输出另计。

```bash
bash tools/fetch_inputs.sh
python e3/tests/check_inputs.py
python run.py check
```

按提示输入通过授权途径获得的 E3 密钥，输入时不显示字符。也可传入密钥文件路径，例如 `bash tools/fetch_inputs.sh "$HOME/.config/scale/e3.key"`，不要传入口令本身。只有全部 56 个文件的 SHA-256 正确，脚本才会安装到 inputs/synerise。下载缓存位于 .e3-download。可在运行前设置 E3_TRANSFER_CACHE 和 SM_DATA 指定其他绝对路径。下载中断后可重复执行，已有 synerise 目录将只做校验。

## 可选的 SSH 同步

如果已通过 GitHub 下载，请跳过本节。

将 lab 换成有权登录源服务器的 SSH 别名，替换输入目录路径。两端都要有 rsync。已有相同输入则直接设置 SM_DATA 指向包含 synerise 子目录的绝对路径，跳过 pull。默认输入为本目录的 inputs，默认输出为 outputs。

```bash
python tools/data.py pull --peer lab:/absolute/path/to/transfer_data --groups e3
python tools/data.py verify
python e3/tests/check_inputs.py
python run.py check
```

## 训练和汇总

只使用已分配的 GPU。每个 worker 需要一张卡，建议预留 10 核和 64 GiB 内存。在已设置 CUDA_VISIBLE_DEVICES 的环境中省略 --gpus。独立服务器之间按种子划分任务，避免重复执行。

```bash
python run.py run --gpus 0,1,2,3
python run.py status
python run.py verify
python summarize.py
```

可用 --seeds 42 43 限定种子，或 --only e3_full_s42 仅跑一项。中断后用相同路径及命令恢复。4 个种子全部完成后生成 outputs/e3_paired.csv 和 outputs/e3_summary.csv。请勿公开上传含用户标签的结果。
