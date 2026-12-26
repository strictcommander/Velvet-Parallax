# 标准测试

这套程序从四台相机的灰度原片量取手持飞机上的四个白圆心，用传统视觉方法独立估计相机参数，逐帧求三维坐标与位移。没有实测距离时，全部长度用相对单位 U 表示。

## 输入

需要这次采集的完整原片目录。每个机位下保留原始的 `manifest.json`、`bmp/frames.csv` 和 `bmp/frame_*.bmp`。机位顺序见 `src/common.py`。原图、点号对应表和结果只保存在测量目录。

四个点按机头朝前的方向编号。1 和 2 分别在右、左主翼，3 和 4 分别在右、左水平尾翼。灰度等值线给出圆心，连续匹配给出轨段。需要对照原图给每段目标轨迹标一次部位。输入表 `anchors.csv` 的列为 `c,frame,idx,point`，分别对应相机序号、原始帧号、该图里的候选号和部位编号。候选号取自 `features.csv`。测量交付版附有完整对应表。

## 分组和尺度

帧号从 0 开始。按原帧号除以 50 的余数分组，四台相机同步分组。

| 余数 | 用途 | 用哪些观测 |
| --- | --- | --- |
| 0 至 29 | 标定 | 黑贴片外框给出初值，主翼和机身自然散点联合求相机与结构 |
| 30 至 39 | 定尺 | 1、2 号点同时有效时的空间直线距离 |
| 40 至 49 | 盲测 | 3、4 号点间距和 3 号点在选定两帧间的位移 |

初始化只提供角点对应和迭代起点，释放全部结构点坐标。相机 0 为坐标原点，X 向右，Y 向下，Z 向前。相机 0 与 1 的光心间距记为 1 B。定尺组主翼间距中位数记为 1 U。每个点仅以本帧中可见的原始圆心求交，不用机体姿态补点。

## 重算

程序在 Python 3.13 下运行。安装 `requirements.txt` 中的依赖，绘图另需中文字体。以下为 PowerShell 示例，从本目录执行。将前三个变量设为本次原片、空输出位置和已有的人工点号表。使用新输出目录，避免改写其他测量。

```powershell
$Raw = "原片目录"
$Out = "新结果"
$Anchors = "已有结果/测量证据/anchors.csv"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -m pip install -r requirements.txt
$Obs = "$Out/测量证据"
$Opt = "$Out/相机标定"
$Ref = "$Out/主翼定尺"
$Sensitivity = "$Out/标定敏感度"
python -B src/detect.py $Raw $Obs
python -B src/photometry.py $Raw $Obs
Copy-Item -LiteralPath $Anchors -Destination "$Obs/anchors.csv"
python -B src/tracks.py $Obs "$Obs/anchors.csv"
python -B src/fit.py $Raw $Obs "$Obs/anchors.csv" $Opt
python -B src/reference.py $Opt $Obs $Ref
python -B src/measure.py $Opt $Obs $Ref $Out
python -B src/holdout.py $Opt $Obs $Ref $Out
python -B src/comparison.py prepare $Out
python -B src/audit.py $Raw $Out
python -B src/influence.py $Opt $Obs $Ref $Sensitivity --jobs 2
python -B src/uncertainty.py $Opt $Obs $Ref $Sensitivity $Out
python -B src/previews.py $Raw "$Out/画面"
python -B src/figures.py $Raw $Out
python -B src/inspection.py $Raw $Obs $Out
python -B src/viewer.py $Out
```

若更换了原图、检测参数或影响候选顺序的软件版本，需要核对人工点号与各轨段。绘图默认使用 Microsoft YaHei，其他字体可用 `figures.py --font` 和 `inspection.py --family` 指定。

## 读结果

打开本地 `逐帧查看.html`，保留同级 `画面` 目录。CSV 文件用 UTF-8 编码。轨迹主表按帧号、点号排列。有效点至少有两机，求解收敛，深度为正，最大锐交角不小于 5°，每机重投影残差不超过 2 px。超差解保留在 raw 列。原片中没确认圆心时，空值不能按零位移处理。

`主翼定尺` 记录帧间离散和按十帧块删一的敏感度。`标定敏感度` 在固定散点对应的前提下，分组去掉标定帧并重算相机。像素残差、相对敏感度和物理测量误差应分别解读。

## 盲测

向受测方提供原始输入和 `盲测题目`。保管人单独保留结果目录。全量坐标和查看器也包含预留帧的数据，不能提前交给受测方。

在 `提交模板.csv` 的副本中填 `valid` 和 `estimate`。所有行使用同一个长度单位，有效填 1 和非负距离，失败填 0 并将读数留空。保管人收到答卷后执行以下命令。

```powershell
python -B src/comparison.py score $Out "答卷.csv" "核对输出目录"
```

程序只用有效主翼定尺行的中位数计算一个换算因子，再读取尾翼参考值。输出列出双方有效状态、共同覆盖量和逐题差值。没有外部实测时，这项核对只能给出两次重建之间的相对差异。
