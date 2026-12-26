# v10 · 双向求解背面可见机位的轮廓姿态

原版用于用轮廓补充飞机姿态。独立入口的扩展包括从本次原图测点和建立轮廓模型。名义搜索线来自本版本源码，按本次图像重新拟合，轮廓不计逐点实测。

## 运行

在本版目录运行。首次使用先检查 Python 和运行库。检查不加载图像、模型或标定。

```bash
python -B programs/run.py --check
python -B programs/run.py --input /data/originals --models /data/Model --cameras A B C D --camera-source /data/calibration/cameras_raw4096.json --landmarks /data/calibration/station_landmarks.json
```

将 A B C D 换成原四机顺序的真实目录名，每台相机目录包含原始 BMP 与 frames.csv。缺帧或标定不匹配即停止。

先离线校准现场镜头方向。外部 A306 参数提供光心、内参和米制比例，场地手标文件只提供固定孔和格点的搜索起点。每次重读原始影像，从开发时段取两组各 23 帧测量，独立求转角。缺少约束或不收敛时停止。

标定耗时、复测偏差和整点留出检查写入本次结果的 field 子目录。XYZ 沿用外部勘测系，单位为米，依赖光心位置未变的假定。完整过程含离线标定，没有现场实时三维测试。

先用本次非留出帧标定四点结构和运动范围，再逐帧回放。首轮标定耗时单列。热图权重的训练用过同一批图像，重放不能当作盲测。

轮廓只提供姿态。姿态表分列记录来源，不把轮廓解当成可见标记。

结果默认写入本版 `results` 下的新目录。有写入范围限制时，可用 `--output-root` 指定项目内的输出父目录，程序自动按版本分开。按 `逐点跟踪.csv` 和 `逐点三维.csv` 核对每一帧。缺测保留原因，三维留空。重投影偏差反映几何自洽程度。

程序、依赖说明和运行参数分别见 `programs`、`dependencies` 和 `configs/version.json`。原图、模型和运行记录不随源码上传。
