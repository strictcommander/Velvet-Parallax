# v7.4 · CoTracker3 三标记在线跟踪

原版用于单机三类标记的初始跟踪。独立入口的扩展包括重新点选，增加同步多机逐点重建，单机明确深度不可观测。

## 运行

在本版目录运行。首次使用先检查 Python 和运行库。检查不加载图像、模型或标定。

```bash
python -B programs/run.py --check
python -B programs/run.py --input /data/originals --models /data/Model
```

默认从首幅原图重新定位角点和圆心，并在纹理信息最强的位置定义散斑点。它与历史点选位置可能不同。

单机只能得到二维坐标。立体测量需各机同步拍摄同一组标记，输入目录按相机名分开。各机首帧要点选相同的角点、圆心和散斑点。

```bash
python -B programs/run.py --input /data/board --models /data/Model --camera-source /data/board.json --cameras cameraA cameraB --manual
```

没有桌面窗口时，把上条命令的 `--manual` 换为 `--manual-terminal`，远程连接请分配交互终端。逐机打开提示中的本次首张原图，依次输入鞍点、圆环中心和同一散斑的整数像素 `x,y`。左上像素中心为 `0,0`，向右和向下为正。输入点仅供第一帧初始化。后续帧都由本版程序测量，缺测时保留空值。两种人工方式不能同时指定，也不接受重定向的坐标文件。

结果默认写入本版 `results` 下的新目录。有写入范围限制时，可用 `--output-root` 指定项目内的输出父目录，程序自动按版本分开。按 `逐点跟踪.csv` 和 `逐点三维.csv` 核对每一帧。缺测保留原因，三维留空。重投影偏差反映几何自洽程度。

程序、依赖说明和运行参数分别见 `programs`、`dependencies` 和 `configs/version.json`。原图、模型和运行记录不随源码上传。
