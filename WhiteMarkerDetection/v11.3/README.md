# v11.3 · 白孔独立重建

本版按 135 至 870 帧处理四路同步 4096 × 3000 灰度 BMP。每次从原图开始，热图只指定搜索窗口。程序在原分辨率测量白孔边缘，用多机立体交会和四个白孔的翼展几何确定初始身份，最后用对称灰度拟合中心。标记与轮廓分列。

## 运行

项目根目录下准备 WhiteMarkerDetection/v11.3、input、Model 和 Calibration/independent。软件环境见 dependencies。原图根目录内每个机位含 frames.csv 和同步 BMP。参数文件来自独立场地勘测，运行时只读。四机顺序与原始标定一致。

```bash
python -Bu WhiteMarkerDetection/v11.3/programs/run.py --check
python -Bu WhiteMarkerDetection/v11.3/programs/run.py \
  --camera-source Calibration/independent/cameras_raw4096.json \
  --landmarks Calibration/independent/station_landmarks.json \
  --workers 12 --cameras BC-PC01-C0 BC-PC01-C1 BC-PC08-C0 BC-PC08-C1
```

工作区外安装 Python 依赖。共享 GPU 服务器须经资源调度。每次新建 results 和 tmp 子目录，支持 --output-root 指定项目内的独立输出父目录。检查命令不加载原图、网络权重或测量参数。

给重建命令追加 `--crossfit-five` 可单独执行五折验收。按连续的 16 帧分组轮换，736 帧各检验一次。各折共用本次单机候选，重新选取 46 张开发段场地曝光，重建独立的机身模板和相机参数，再区分单机与其余三机。结果保存在五个 fold_N 子目录，全段状态和逐个缺测原因汇总在 strict_view.json 和全部留机状态.csv。验收耗时单列。

## 结果与限制

从首帧起每 16 帧一组，每五组留出第三组。仅用开发段的固定地标及动态白孔估计各机转角、等焦距、主点、双径向与双切向畸变。按外部记录固定三台未转向相机的光心，允许转向相机光心随角度一同重估。外部勘测系、四孔基座系分别保存。米制尺度依赖勘测假设。

- status.json 记录总墙钟，stages.jsonl 分列计算阶段。拍摄时间戳单独保留。
- camera_models.npz 保存标定前后相机及训练点，joint.json 报告光心差异、场地复测和联合求解收敛。
- camera_effect.npz 固定最终像点，分别用自由交会标定和带形变约束的标定求三维。正式坐标始终取逐点直接交会值。
- 相机表 P 按 fx、fy、cx、cy、k1、k2、p1、p2、k3 排列，k3 为零，单位依次是像素和无量纲系数。T 将勘测系三维坐标映射到相机系，长度单位为米。
- 机体系原点在主翼左右两孔中点，x 向机头，y 向右，z 向下。联合标定允许各孔偏离同一机身模板，偏差尺度取自开发段像面噪声与六条测量边长的波动，不能当作独立形变真值。
- field_cross.npz 按完整场地地标留出复核，使用固定的动态对应，不能当成全流程独立盲测。
- outline/thickness.json 保存同一组曝光中估计的表观半厚度。对照固定当前亮边及其权重，按 16 帧连续分组和单机分别移出复算，记录条件标准误及可观测组数。该量描述成像外缘，与实物厚度可能有差别。
- outline_audit/summary.json 在既定开发时间窗内遮蔽标记位置和姿态，再以双向轮廓求解。固定本轮相机和标记模板，单列无解帧。对照结果不参与正式位姿。两组并行，耗时不可简单相加。
- rigid_metrics.json 和逐点刚体复核.csv 分列直接交会误差、刚体模型误差与姿态来源。
- 逐点跟踪.csv、逐点三维.csv、飞机姿态.csv 保留缺测和来源。无双目观测的白孔不填写三维坐标。
- strict_view.npz 将每台相机和其他三机分别重新定名，对留段中能独立确认的同名点比较预测位置。无法独立定名和不可交会的情形分别统计。
- 留出段只隔离本轮几何估计。已有热图网络与同一批影像相关，不能视作新拍摄盲测。重投影误差反映几何一致性，不能取代实物真值。
