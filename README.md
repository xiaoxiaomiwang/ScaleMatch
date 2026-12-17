# ScaleMatch 跨服务器运行包

此分支独立于 main。完整实验代码、配置、依赖清单、测试、输入索引及中文说明位于加密归档中。用户级数据、预测、模型权重和解密密钥由数据持有者通过授权通道提供。分支不包含明文数据或密钥。

## 在已授权的目标服务器取回实验

需要 Linux、Git、Bash、Python 3.10、GNU tar、rsync 3 和 GnuPG 2.2+。两端需有 rsync，并通过 SSH 访问数据源。下方的 lab 和目录请替换为数据持有者提供的地址。

```bash
git clone --depth 1 --single-branch --branch experiments/scale-transfer https://github.com/xiaoxiaomiwang/ScaleMatch.git scale-transfer
cd scale-transfer
export SOURCE='lab:/absolute/path/to/transfer_data'
bash setup.sh "$SOURCE" e3
cd suite
cat README.md
```

- `e3` 单独约 8.63 GiB。可先取回运行。
- `e1` 单独约 80.81 GiB。
- `e950` 单独约 173.64 GiB，含两套本地模型。
- `all` 共 182.54 GiB，按共享输入去重。建议预留 250 GiB 可用配额。
- `code` 只解包代码及完整说明，不复制训练输入。

脚本先校验归档，再从授权源临时读取包密钥，解包完成后清理临时文件。也可用 SM_KEY_FILE 指向离线提供的本地密钥文件。请通过可信渠道核对分支提交及脚本，切勿将密钥上传或贴进命令行。脚本不会安装依赖、占用 GPU 或提交训练。

输入默认存入 suite/inputs。可在首次运行前设置绝对路径 SM_DATA。中断后在分支根目录重跑相同命令。追加其他组时运行 `bash setup.sh "$SOURCE" e1 e950`。若目标机不能主动 SSH 到源机，请由源机使用包内的反向推送工具。
