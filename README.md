# szy 代码与说明

本仓库保存飞机标记点跟踪与多机三维重建的各版本程序、运行配置和文字说明。原始实验数据、完整结果和运行环境保留在服务器，不随本仓库上传。

## 从原图开始

- v1 到 v6 的入口和命令见[独立重放说明](flightlab/standalone/README.md)。各版调用各自的识别算法，按本次测得的同名点做三维重建。v6 的试跑权重与正式模型分开使用。
- v7 到 v11.1 从下表进入各自目录。小数版本号按文字保留，每个目录独立存放所需的程序和配置。
- 每次测量都从空输出目录开始。程序只读原图、独立测量资料、已明确选定的固定权重和通用软件。没有足够视角时保留缺失，不能从单帧单机坐标直接得到实测深度。

### 相机数量和坐标

| 使用场景 | 需要的输入 |
| --- | --- |
| v1、v2 多机扩展 | 用 `--cameras` 按标定顺序给出至少两台相机。双机须用 `--current-cameras` 指定当前独立标定。 |
| v2.1 到 v10.2 的飞机历史算法 | 保留原四机及其顺序。三标记版本另见下一行。 |
| v7.4、v7.5 三标记 | 单机输出二维轨迹。两台及以上同步相机需独立标定，并在各机首图指定相同物理点。 |
| v11、v11.1 纯黑点 | 机位按名称和顺序配置。通过场地固定点重估视轴至少需要三个不共线的光心。已有独立现场外参时可使用[参考相机入口](flightlab/standalone/README.md#v11-与-v111-专用入口)。 |

增加相机时还要提供同一时刻的原图、时钟和相应标定。留出一台后，至少还需两台相机看到同一个点才可独立交会。黑点构型定义的姿态轴和中心需要额外的机体测量，才能对应机头方向和实际重心。

## v7 至 v11.1 独立程序导航

27 个版本各有一套程序。每个小数版本单独保留，v8.1 与 v8.10 是两版。点开版本可看输入要求、原算法、新增的重建步骤和运行命令。

| 版本说明 | 识别或跟踪方法 | 启动程序 |
| --- | --- | --- |
| [v7](v7_CoTracker3/README.md) | CoTracker3 | [run.py](v7_CoTracker3/programs/run.py) |
| [v7.1](v7.1_BootsTAPIR/README.md) | BootsTAPIR | [run.py](v7.1_BootsTAPIR/programs/run.py) |
| [v7.2](v7.2_TAPNext++/README.md) | TAPNext++ | [run.py](v7.2_TAPNext++/programs/run.py) |
| [v7.3](v7.3/README.md) | 三种跟踪器各自触发原图灰度精测 | [run.py](v7.3/programs/run.py) |
| [v7.4](v7.4_CoTracker3/README.md) | CoTracker3 三标记在线跟踪 | [run.py](v7.4_CoTracker3/programs/run.py) |
| [v7.5](v7.5/README.md) | 在线跟踪与三类原图光度定位 | [run.py](v7.5/programs/run.py) |
| [v8](v8_HeatmapCNN/README.md) | 热图与原图灰度测点，单帧几何分配 | [run.py](v8_HeatmapCNN/programs/run.py) |
| [v8.1](v8.1/README.md) | 灰度测点和跨帧唯一路径 | [run.py](v8.1/programs/run.py) |
| [v8.2](v8.2/README.md) | 原图梯度边缘定位 | [run.py](v8.2/programs/run.py) |
| [v8.3](v8.3/README.md) | 整组测量并行 | [run.py](v8.3/programs/run.py) |
| [v8.4](v8.4/README.md) | 逐相机拆分测量 | [run.py](v8.4/programs/run.py) |
| [v8.5](v8.5/README.md) | 顺序逐帧输出 | [run.py](v8.5/programs/run.py) |
| [v8.6](v8.6/README.md) | 顺序逐帧解析雅可比 | [run.py](v8.6/programs/run.py) |
| [v8.7](v8.7/README.md) | 逐相机并行与解析雅可比 | [run.py](v8.7/programs/run.py) |
| [v8.8](v8.8/README.md) | 逐峰并行 | [run.py](v8.8/programs/run.py) |
| [v8.9](v8.9/README.md) | 逐峰并行及并发身份初始化 | [run.py](v8.9/programs/run.py) |
| [v8.10](v8.10/README.md) | 整段独立光度对称中心 | [run.py](v8.10/programs/run.py) |
| [v8.11](v8.11/README.md) | 逐帧光度对称中心 | [run.py](v8.11/programs/run.py) |
| [v8.12](v8.12/README.md) | 背景斜率联合估计，未采用试验 | [run.py](v8.12/programs/run.py) |
| [v8.13](v8.13/README.md) | 对称中心与几何并发 | [run.py](v8.13/programs/run.py) |
| [v9](v9_EllipseNet/README.md) | EllipseNet 全窗 | [run.py](v9_EllipseNet/programs/run.py) |
| [v9.1](v9.1/README.md) | EllipseNet 连通区域 | [run.py](v9.1/programs/run.py) |
| [v10](v10/README.md) | 双向求解背面可见机位的轮廓姿态 | [run.py](v10/programs/run.py) |
| [v10.1](v10.1/README.md) | 四视角轮廓姿态 | [run.py](v10.1/programs/run.py) |
| [v10.2](v10.2/README.md) | 对称中心及轮廓分列姿态 | [run.py](v10.2/programs/run.py) |
| [v11](v11_独立黑点/README.md) | 独立黑点测量、构型与逐帧姿态 | [run.py](v11_独立黑点/programs/run.py) |
| [v11.1](v11.1_独立黑点/README.md) | 用点间差向量判定几何维数，独立复核共视不足时的姿态 | [run.py](v11.1_独立黑点/programs/run.py) |

### v11 和 v11.1 纯黑点重建

按[独立包说明](v11_独立黑点/README.md)准备原图、独立标定和软件环境，在工作区根目录运行。首条只检查依赖并编译两个原生库，第二条才开始解算。

```bash
python -B v11_独立黑点/programs/run.py --check
python -B v11_独立黑点/programs/run.py --workers 6
```

[v11.1](v11.1_独立黑点/README.md) 将点集维数的判定改为对点间差向量求秩。只有两枚共视黑点时，它们不能单独确定刚体姿态。使用该版本时，将命令中的目录名改为 `v11.1_独立黑点`。两个版本分别来自本版程序和原始输入，不共享任何计算结果。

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
- v11 的[独立包](v11_独立黑点/)自带本版核心程序。开发源码与封存后对照工具见 [flightlab/black](flightlab/black/)。黑点求解不读取历史跟踪或姿态结果。

## 文件范围

- `004`：三个批次的评估、可视化程序和说明，图片及评估输出保留在服务器。

- `v1` 至 `v5`：各阶段的程序与版本说明，原有目录名和文件内容保持不变。
- `v5_speed_validation_20261124`：速度验证程序。
- `v6`：四点识别程序、标注页面、测试、固定配置和阶段说明；数据、权重、训练结果及安装后的依赖保留在服务器。
- `MoSE3`：本项目的安装、运行辅助脚本和任务脚本。
- `目录说明.md`、`版本路径映射.json`：已有目录及历史路径说明。
- 分析、比较和整理目录中只保留已审核的代码和文字说明；Markdown 可能引用仅在服务器保存的图片或结果。

本仓库不包含实验图片、视频、模型权重、完整识别结果、运行日志、缓存、测试产物、虚拟环境和安装后的依赖。旧版程序使用的输入清单也由服务器保管。

## 外部依赖

MoSE3 上游仓库：https://github.com/mose3-tracker/MoSE3

服务器中该依赖位于 `/home/em/szy/MoSE3/repo`，本次检查的版本为 `bfd2ab3`，没有未提交的已跟踪文件修改。上游源码、权重和 Python 环境不重复上传。部分程序依赖现有服务器目录，下载此仓库后仍需准备相应环境和实验输入。

## 日常提交

现有代码或说明修改后，在 VS Code 中暂存需要的文件，填写提交说明，再推送到本仓库。

`.gitignore` 使用精确文件清单，未列出的新文件默认忽略。新增代码或说明时，先确认不含凭据、实验数据或大结果，再在 `.gitignore` 中加入对应文件及父目录的放行规则。不要用强制添加绕过此范围。
