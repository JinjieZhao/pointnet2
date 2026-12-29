# PointNet++ · Python 3.11

2020 年硕士论文配套的点云部件分割实验，基于 [charlesq34/pointnet2](https://github.com/charlesq34/pointnet2)，保留 [MIT 许可](LICENSE)、[上游说明](README.upstream.md)和原实验的 gRPC、REST 接口。[旧环境脚本](docs/archive/)仅供查阅。

## Windows 本机演示

安装 uv，在仓库根目录用 PowerShell 运行。项目固定 Python 3.11 和 TensorFlow 2.15.1，Windows x64 CPU 上无需 CUDA、编译器、数据集或权重。

```powershell
uv sync --locked
uv run python -m part_seg.evaluate_part --allow-random-init
uv run pytest -v
```

默认生成一组 2048 点的合成点云，通过完整的 `pointnet2_part_seg` 网络，打印标签形状 `(1, 2048)` 和前 10 个标签。**随机初始化只验证流程，输出没有分割精度意义。** 如已有 SSG 权重，将 `--allow-random-init` 换成 `--checkpoint log/model.ckpt`，传入文件前缀，省略 `.index`。仓库不含预训练权重，指定的权重缺失时会报错。

## 本机接口

每行先在一个终端启动服务，再在另一终端运行客户端。按 Ctrl+C 关闭服务。两端都支持 `--host`、`--port` 和 `--num-point`，仅限 IPv4 回环地址，点数须一致。

| 接口 | 服务端 | 客户端 |
| --- | --- | --- |
| gRPC · 127.0.0.1:50051 | `uv run python -m part_seg.server --allow-random-init` | `uv run python -m rpc.client --count 2` |
| REST · 127.0.0.1:5001 | `uv run python -m part_seg.app --allow-random-init` | `uv run python -m rest.rest_client` |

- 每次传入 `N × 6` 数组，前三列为 XYZ，后三列为法向量。服务端将 XYZ 居中并缩放至单位球，返回 `1 × N` 的部件编号，范围 0–49。
- 兼容 ShapeNet 的 `N × 7` 输入。第七列为真实部件编号，沿用原实验用首点标签推断物体类别，仅在该类别的部件中选择。无标签时请发六列。
- [gRPC 协议](rpc/pointnet2.proto)使用双向流 `Point.Segment`，每条消息的 `ndarray` 为禁用 pickle 的 NumPy `.npy` 字节。REST 向 `/point` 发送 POST，JSON 请求与响应均使用 `ndarray` 字段。客户端加 `--method GET` 可复现原实验带 JSON 请求体的 GET。

## 数据与训练

客户端和本地演示默认使用合成点云。将 [ShapeNetPart](data/README.md) 解压到 `data/shapenetcore_partanno_segmentation_benchmark_v0_normal/` 后，加 `--dataset` 可从测试集抽样，也可用 `--dataset 路径` 指定根目录。训练脚本接受 `--data-root 路径`。

```powershell
uv run python -m part_seg.train --batch_size 1 --max_epoch 1 --log_dir log
uv run python -m part_seg.evaluate_part --checkpoint log/model.ckpt --dataset
uv run python -m part_seg.train_one_hot --batch_size 1 --max_epoch 1 --log_dir log_msg
```

服务使用 SSG 权重。MSG one-hot 训练另外输入物体类别，权重与 SSG 不通用。完整数据集训练在 CPU 上较慢。分类和室内场景训练另需手动准备 ModelNet40 或 ScanNet 数据，导入模块不会下载数据。

## 开发与测试

模型使用 `tf.compat.v1` 图模式。采样、分组与插值优先加载对应的本地原生库，缺失或加载失败时使用纯 TensorFlow。可在启动前设置 `$env:POINTNET2_FORCE_TF = "1"` 强制使用回退实现。测试自动启用 CPU 回退，覆盖算子、模型前向、两种部件分割网络的单步训练、权重保存与恢复、编解码和两个服务的回环请求。

修改协议后，在仓库根目录重新生成 Python 文件。

```powershell
uv run python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. rpc/pointnet2.proto
```
