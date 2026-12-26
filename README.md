# Velvet Parallax · 白点跟踪与三维测量

## 新版入口

- [v11.7](WhiteMarkerDetection/v11.7/README.md)　独立标定并行求解，轮廓采样和投影导数在本次迭代内复用

- [v11.6](WhiteMarkerDetection/v11.6/README.md)　开发集内联合估计四点形状与观测尺度，分开交付直接交会和条件预测

- [v11.5](WhiteMarkerDetection/v11.5/README.md)　隔离单机后由其他机位预测可辨的四孔形状，同时保留刚体参照与直接交会

- [v11.4](WhiteMarkerDetection/v11.4/README.md)　按整条翼缘的相关误差和独立运动估计作原图联合求解，保留无约束位姿与观测状态

- [v11.3](WhiteMarkerDetection/v11.3/README.md)　按原图学习翼缘表观厚度，分开核验标记姿态和轮廓姿态。

- [v11.2](WhiteMarkerDetection/v11.2/README.md)　联合估计镜头畸变和标记形变，支持独立五折时段核验。

- [v11.1](WhiteMarkerDetection/v11.1/README.md)　从原图局部解码，联合标定并按留出时段复核相机和机体姿态。

- [v11](WhiteMarkerDetection/v11/README.md)　单次原图检测，多视角四孔定名，联合标定与分段留机复核。

所有白点程序按版本保存在 [WhiteMarkerDetection](WhiteMarkerDetection/)。纯黑点的原 v11 和 v11.1 已分别迁往独立仓库的 v1 和 v1.1。两个项目各自编号。原图、标定、训练权重、实验记录和历史结果仍由项目持有者单独保管。

## 选择程序

- v1 至 v6 可通过[历史重放入口](flightlab/standalone/README.md)启动。v6 的正式权重与试跑权重分开核查。
- v7 至 v10.2 的入口和依赖见下表。v8.1 与 v8.10 是不同版本。
- 四机飞机测量按标定文件顺序传入机位。v7.4、v7.5 另用于单机实验，单机自身无法测得独立深度。
- 四机标定、逐点交会和整机姿态分别核查。仅同名点由多视角直接测得时才能做逐点交会。轮廓提供的姿态不计入实测点数。

| 版本说明 | 识别或跟踪方法 | 启动程序 |
| --- | --- | --- |
| [v7](WhiteMarkerDetection/v7_CoTracker3/README.md) | CoTracker3 | [run.py](WhiteMarkerDetection/v7_CoTracker3/programs/run.py) |
| [v7.1](WhiteMarkerDetection/v7.1_BootsTAPIR/README.md) | BootsTAPIR | [run.py](WhiteMarkerDetection/v7.1_BootsTAPIR/programs/run.py) |
| [v7.2](WhiteMarkerDetection/v7.2_TAPNext++/README.md) | TAPNext++ | [run.py](WhiteMarkerDetection/v7.2_TAPNext++/programs/run.py) |
| [v7.3](WhiteMarkerDetection/v7.3/README.md) | 三种跟踪器各自触发原图灰度精测 | [run.py](WhiteMarkerDetection/v7.3/programs/run.py) |
| [v7.4](WhiteMarkerDetection/v7.4_CoTracker3/README.md) | CoTracker3 三标记在线跟踪 | [run.py](WhiteMarkerDetection/v7.4_CoTracker3/programs/run.py) |
| [v7.5](WhiteMarkerDetection/v7.5/README.md) | 在线跟踪与三类原图光度定位 | [run.py](WhiteMarkerDetection/v7.5/programs/run.py) |
| [v8](WhiteMarkerDetection/v8_HeatmapCNN/README.md) | 热图与原图灰度测点，单帧几何分配 | [run.py](WhiteMarkerDetection/v8_HeatmapCNN/programs/run.py) |
| [v8.1](WhiteMarkerDetection/v8.1/README.md) | 灰度测点和跨帧唯一路径 | [run.py](WhiteMarkerDetection/v8.1/programs/run.py) |
| [v8.2](WhiteMarkerDetection/v8.2/README.md) | 原图梯度边缘定位 | [run.py](WhiteMarkerDetection/v8.2/programs/run.py) |
| [v8.3](WhiteMarkerDetection/v8.3/README.md) | 整组测量并行 | [run.py](WhiteMarkerDetection/v8.3/programs/run.py) |
| [v8.4](WhiteMarkerDetection/v8.4/README.md) | 逐相机拆分测量 | [run.py](WhiteMarkerDetection/v8.4/programs/run.py) |
| [v8.5](WhiteMarkerDetection/v8.5/README.md) | 顺序逐帧输出 | [run.py](WhiteMarkerDetection/v8.5/programs/run.py) |
| [v8.6](WhiteMarkerDetection/v8.6/README.md) | 顺序逐帧解析雅可比 | [run.py](WhiteMarkerDetection/v8.6/programs/run.py) |
| [v8.7](WhiteMarkerDetection/v8.7/README.md) | 逐相机并行与解析雅可比 | [run.py](WhiteMarkerDetection/v8.7/programs/run.py) |
| [v8.8](WhiteMarkerDetection/v8.8/README.md) | 逐峰并行 | [run.py](WhiteMarkerDetection/v8.8/programs/run.py) |
| [v8.9](WhiteMarkerDetection/v8.9/README.md) | 逐峰并行及并发身份初始化 | [run.py](WhiteMarkerDetection/v8.9/programs/run.py) |
| [v8.10](WhiteMarkerDetection/v8.10/README.md) | 整段独立光度对称中心 | [run.py](WhiteMarkerDetection/v8.10/programs/run.py) |
| [v8.11](WhiteMarkerDetection/v8.11/README.md) | 逐帧光度对称中心 | [run.py](WhiteMarkerDetection/v8.11/programs/run.py) |
| [v8.12](WhiteMarkerDetection/v8.12/README.md) | 背景斜率联合估计，未采用试验 | [run.py](WhiteMarkerDetection/v8.12/programs/run.py) |
| [v8.13](WhiteMarkerDetection/v8.13/README.md) | 对称中心与几何并发 | [run.py](WhiteMarkerDetection/v8.13/programs/run.py) |
| [v9](WhiteMarkerDetection/v9_EllipseNet/README.md) | EllipseNet 全窗 | [run.py](WhiteMarkerDetection/v9_EllipseNet/programs/run.py) |
| [v9.1](WhiteMarkerDetection/v9.1/README.md) | EllipseNet 连通区域 | [run.py](WhiteMarkerDetection/v9.1/programs/run.py) |
| [v10](WhiteMarkerDetection/v10/README.md) | 双向求解背面可见机位的轮廓姿态 | [run.py](WhiteMarkerDetection/v10/programs/run.py) |
| [v10.1](WhiteMarkerDetection/v10.1/README.md) | 四视角轮廓姿态 | [run.py](WhiteMarkerDetection/v10.1/programs/run.py) |
| [v10.2](WhiteMarkerDetection/v10.2/README.md) | 对称中心及轮廓分列姿态 | [run.py](WhiteMarkerDetection/v10.2/programs/run.py) |
### v7 至 v10.2 从原图运行

在所选版本目录中，先按 `dependencies` 准备运行环境。用 `python -B programs/run.py --check` 检查软件依赖。该命令不加载原图和模型。完成原图重放后，再核对逐点跟踪、三维坐标和缺失记录。

四机飞机版的运行示例见下方。按标定文件顺序填写相机目录名，每个目录应包含原始 BMP 和 `frames.csv`。独立场地标定包含固定基准的重新测量。其耗时与跟踪耗时分开记录。

```bash
python -B programs/run.py --input /data/originals --models /data/Model \
  --cameras A B C D \
  --camera-source /data/calibration/cameras_raw4096.json \
  --landmarks /data/calibration/station_landmarks.json
```

- 各版本分别携带所需程序和配置。隔离运行时只挂载本版程序、原图、指定的独立标定和固定模型，输出写入新目录。实验输入、权重和运行结果由使用者另行准备。
- v7.3 分别保留三种跟踪器的重放路线。v7.4、v7.5 的单机原图只提供二维观测。测量独立深度时，须用同步多机图像，确认每个视角指向同一物理点。
- v8.12 保留为未采用的实验。部分热图权重使用过本次拍摄数据，重放结果只能说明重现能力。
- v10 系列把点测量和轮廓姿态分列。只有同一时刻在多台相机上独立观测到的同名点才可以直接三角测量。

## 运行环境

服务器从项目目录启动时，给各版程序显式传入 --workspace 并指定包含本仓库、原图与标定的实体项目根目录。共享设备须先取得现有队列分配。原始相机镜头及机位改变后需要重新标定。

较早版本需要单独部署 [MoSE3](https://github.com/mose3-tracker/MoSE3) 以及所选版本的依赖。数据、模型、测试与构建产物不随源码发布。新增文件按 .gitignore 中的清单检查后逐项提交。
