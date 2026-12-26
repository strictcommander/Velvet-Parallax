# 从原图单独重放

白点实体目录为 WhiteMarkerDetection。重放命令从项目根目录运行。各次任务都新建输出，原图和固定推理权重只读。Linux 需要 bubblewrap。已有服务器需先经统一队列分配资源。源码不包含输入、现场配置、标注、训练权重或运行结果。

```bash
python -B flightlab/standalone/launch.py list
python -B flightlab/standalone/launch.py v2 \
  --camera-source Calibration/independent/cameras_raw4096.json \
  --landmarks Calibration/independent/station_landmarks.json
```

上例从原始四机图像开始。外部勘测提供镜头参数和光心，场地标注只标识固定孔和格点的初始位置。每次从原图重测两组各 23 帧的场地信息，重新求相机朝向。未经现场修正的勘测方向不能直接用作当前外参。

| 版本 | 实际运行范围 |
|---|---|
| v1 | 固定参考点、六帧窗口和一帧重叠，新增本次原图自动找参考点。可以用 `--manual` 在原图点击。原预测还需独立核实身份 |
| v2 | 逐幅运行原四圆检测器，新增按已知物理身份连接连续记录 |
| v2.1、v3、v3.1 | 每次从空目录开始重新扫描、选择参考和推理 |
| v4、v4.1、v4.2、v5 | 使用本版跟踪程序及指定的软件库。运行中产生的缓存只在当次可见 |
| v6 | 用 `--release` 指定通过独立四点验证的正式模型。缺少合格模型时立即停止，试跑模型不能代替 |
| v7 至 v10.2 | 直接运行各自实体目录的 programs/run.py。服务器分离环境需显式传入 `--python`，也可指定 `--vision-dir` 和 `--package-root`。具体原图和模型要求见各版说明 |
| v11 和 v11.1 | 分别转交各自的纯黑点专用入口，历史算法、姿态、跟踪目录和候选都不挂入该进程 |

## 四机整段和分阶段运行

v1 至 v6 的整段入口先逐项核对相机目录，再按目录只读挂载，避免逐个挂载 2,944 张图片超出系统参数上限。135 到 870 帧每台相机应有 736 张对应的 BMP 和一份 `frames.csv`，遇到链接、缺帧或额外文件立即退出。短片段仍逐文件挂载。v1 的自动起点按机位并行查找。v7 至 v7.3 可在同一机位内分段并行搜索，程序先核清所有更早的帧，再接受最早能明确识别身份的帧。`query_prefix.json` 保留实际预读、未命中和缺失机位。人工选择仍按机位顺序进行，连续模型跟踪不切段。

v2.1、v3、v3.1、v4、v4.1 和 v4.2 也可在同一次运行内分开使用 CPU 和 GPU。每次先新建空目录，运行本版原始扫描程序。后续仅把本次产生的检测、配置和完成记录只读挂回本版。原生程序会如实记录 `scan_reused=true`，表示同一任务的两阶段接续。不能导入指定旧目录。普通入口仍要求从零扫描。原始图像、独立场地标注以及固定模型权重均只读。

```bash
python -B flightlab/standalone/phased_launch.py v4.2 --workers 4
```

以上命令须已在显卡获准的队列内。扫描阶段没有显卡设备，接续阶段才开放显卡。两次挂载清单、输入文件元数据和每幅图的检测记录都保存在本版的新目录里。输出的 `wall_seconds` 为两个阶段各自运行时间之和，`gap_seconds` 为中间等待，`total_elapsed_seconds` 为从头到尾的时长。并行时的计时不能作为单独占用设备的速度。

## CPU 初始化与显卡排队

v7 至 v7.3 可在现场标定和原图选点后申请显卡。v8 至 v8.12、v9、v9.1 和 v10 至 v10.2 可在同一次独立运行中先完成现场标定与机体初始化，再申请显卡。v8.13 保留已复核的原入口。无外部分阶段调度器时，仍按各版说明独立运行。服务器上按已有资源队列启动。

分阶段调度器为每次任务设置 `BLACK_GPU_JOB=1` 和 `BLACK_GPU_PHASED=1`，并用 `BLACK_GPU_CONTROL` 指定项目内 `flightlab/work/black11/main/split_pool` 下独占的真实子目录。外层把本次新输出目录写入 `output.path`，控制目录不挂入识别进程。初始化完成后内层写入 `gpu.request`。调度器确认设备、显存和项目内独占许可后，才能在该次输出目录新建 `gpu.granted`。隔离进程退出后外层写入 `gpu.done` 并注明退出码。切勿预填许可文件或复用旧输出。

比较速度时，`status.json` 记录含排队的总时长，`gpu_wait.json` 单列等待许可的秒数。逐帧测量速度从本版 `measurements.jsonl` 首组开始到末组完成计算。它不含现场标定、机体初始化、等待显卡、导出和后续轮廓求解。

## 原纯黑点 v11 与 v11.1 的历史入口

此处的两个旧参数仅供兼容，不代表白点新版本。使用历史入口需要先将独立的黑点仓库部署到项目目录下的 BlackMarkerDetection，分别对应其 v1、v1.1。

使用 v11.1 时将命令中的版本名替换为 `v11.1`，程序只挂载所选版本的核心源码。每个版本从自己的空目录读原图并重建。

```bash
python -B flightlab/standalone/launch.py v11 --input input --cameras A B C D \
  --camera-source Calibration/independent/cameras_raw4096.json \
  --landmarks Calibration/independent/station_landmarks.json \
  --regions Calibration/independent/station_regions.json --workers 6
```

将 A B C D 换成实际机位名。此命令调用独立程序的 `black_run.py all`，结果在本次输出的 `black` 子目录。若采用独立原始机位参考系，去掉两个场地手标文件，改传 `--reference-camera A`，A 必须是这次选用的机位名。只有原始外参可用于当前现场时才可采用这种方式。场地固定点重估视轴需要至少三个不共线的光心。两机模式留出一机后，直接交会误差不可测，同号点的缺测和三维失败分别保留。

## 多机范围

v1、v2 可读两个及以上同步机位的 4096 × 3000 灰度原图。新机位按 `--cameras` 指定的顺序创建目录。各目录应有 `frames.csv` 和 `frame_六位帧号.bmp`，索引列为 index、file、timestamp。默认帧区间为 135 至 870，连续子段用 `--first` 和 `--last`。双机缺少独立的第三个光心，必须提供当前现场实测的双机外参。

```bash
python -B flightlab/standalone/launch.py v2 \
  --input input/rig --cameras left right \
  --current-cameras Calibration/rig/current.json
```

现场相机 JSON 以机位名为键。每项需提供 width、height、K、R、t、meters_per_unit 和 distortion_opencv，R 和 t 表示世界到相机的变换。畸变参数按 OpenCV 的 k1、k2、p1、p2、可选 k3 排列。相机数不足、几何退化和非正深度时保留未解状态。该参数与原始勘测加孔格重标两种方式互斥。

v2.1 至 v6 以及 v7 至 v10.2 的专有飞机算法沿用原四机限制。v7.4、v7.5 的三标记单机原图只能得到二维坐标，多机测量必须使用同步图像、独立标定和各机首帧相同物理点的点击。

## 同口径验证

标定和逐点三维属于独立入口新增能力。重投影偏差用于检查几何一致性，不能证明物理身份正确。对比仅接受本次完整且自动运行的结果。分帧记录可见、未识别和三维失败情况。原图、时钟、相机、运动点身份和统计定义必须一致。

```bash
python -B flightlab/standalone/compare_runs.py <本次路径一> <本次路径二> \
  --labels main_right --segment 183 246
```

该例只比较共同覆盖的连续区间。全段比较时省略 `--segment`。逐段数量、当前与最佳比例、95% 数量要求、可交会点数和像素偏差会单独输出。原图自动查询的网络预测需与已核实的物理点分组统计。

## v6 单独试跑

本机共享调度须使用 GPU 空闲队列。正式识别必须用 `--release` 选择通过四点验证的模型。原版提供的三个试验模型须显式选 `--trial`，只按原版试跑条件运行。两种模式互斥。试跑不能作为正式识别验收。

```bash
python -B flightlab/standalone/launch.py v6 --trial pilot_evaluated_20261125 \
  --camera-source Calibration/independent/cameras_raw4096.json \
  --landmarks Calibration/independent/station_landmarks.json
```

其他两个模型名是 `pilot_precise_evaluated_20261125` 和 `pilot_regression_evaluated_20261125`。模型输入限定为所选模型的配置和权重。原版还要求配套的试跑评估文件存在，不使用其中的评测数值。模型顺序、身份及图像来源按原程序检查。每次试跑使用带“试跑”字样的新目录，保留原始逐帧缺失标记，按该次识别输出单独交会。

三标记的多机首帧选点可使用图形窗口 `--manual` 或交互终端 `--manual-terminal`。两者互斥。终端模式显示原片路径，操作者按本次首图依次输入鞍点、圆环中心、散斑的整数像素 `x,y`。每台相机必须选中相同的物理点，不支持读入坐标文件或重用旧结果。
