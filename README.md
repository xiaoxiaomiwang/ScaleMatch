# ScaleMatch E9 50% 迁移包

代码包包含两种运行方式所需的源码、命令、依赖版本、校验和五折原型生成的全部 20 个输入。完整训练还需独立的数据分支，模型权重在本机复用或按脚本从 ModelScope 下载。仅在有权访问原数据的服务器使用，解密文件通过独立渠道传递。密钥不进入 Git。

## 从新服务器开始

需要 Linux、Bash、Git、GnuPG、Python 3.10。先将 E950 密钥文件经可信渠道保存到仓库以外，例如 ~/.private/E950-decryption.key，文件权限设为 600。也可省略 unpack.sh 的参数，按提示输入密钥。

```bash
git clone --depth 1 --single-branch -b experiments/e950 https://github.com/xiaoxiaomiwang/ScaleMatch.git E950
cd E950
bash unpack.sh "$HOME/.private/E950-decryption.key"
cd suite
cat README.md
```

只需要生成五折原型时，按 suite/README.md 的安装、权重和模式一执行，无需完整数据分支。四张已分配的 A100 可运行以下命令。

```bash
bash job.sh quick --gpus 0,1,2,3
bash job.sh quick-verify
```

需要在外机完成端到端训练时，按完整训练输入分支的说明准备数据，再按 suite/README.md 的模式二运行。两种方式任选其一，先确认本机和外机的折号不重叠。
