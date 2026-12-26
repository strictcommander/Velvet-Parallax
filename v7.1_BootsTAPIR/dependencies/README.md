# 运行环境

Linux、Python 3.12、bubblewrap、CUDA 版 PyTorch 和 NVIDIA 驱动。Python 依赖版本见 requirements.txt。
安装含 tapnet.torch.tapir_model 的 TAPNet。

模型只读，从 `--models` 指定的目录读取以下相对路径。

- `BootsTAPIR/causal_bootstapir_checkpoint.pt`

分开安装的服务器环境使用 `--server --python 解释器路径 --package-root 第三方安装根目录 --vision-dir OpenCV安装目录`，原图推理需经统一 GPU 调度。其他机器需在项目外的独立环境安装依赖。
