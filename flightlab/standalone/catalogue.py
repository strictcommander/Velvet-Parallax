"""按正式版本列出原有范围、隔离执行入口和新增扩展。编号是文本，例如 8.10 与 8.1 不同。"""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import os

BASE = Path(__file__).resolve().parents[2]
LAB = BASE / 'flightlab'


def camera_names():
    if 'HISTORICAL_CAMERAS' in os.environ:
        names = tuple(json.loads(os.environ['HISTORICAL_CAMERAS']))
        if len(set(names)) != len(names) or any(not c or c in ('.','..') or Path(c).name != c for c in names):
            raise ValueError('相机目录名不合法')
        return names
    return tuple(sorted(p.parent.name for p in (BASE/'input').glob('*/frames.csv') if p.is_file()))


AIR = camera_names()
PACKAGES = {"v7": "v7_CoTracker3",
            "v7.1": "v7.1_BootsTAPIR",
            "v7.2": "v7.2_TAPNext++",
            "v7.3": "v7.3",
            "v7.4": "v7.4_CoTracker3",
            "v7.5": "v7.5",
            "v8": "v8_HeatmapCNN",
            "v8.1": "v8.1",
            "v8.2": "v8.2",
            "v8.3": "v8.3",
            "v8.4": "v8.4",
            "v8.5": "v8.5",
            "v8.6": "v8.6",
            "v8.7": "v8.7",
            "v8.8": "v8.8",
            "v8.9": "v8.9",
            "v8.10": "v8.10",
            "v8.11": "v8.11",
            "v8.12": "v8.12",
            "v8.13": "v8.13",
            "v9": "v9_EllipseNet",
            "v9.1": "v9.1",
            "v10": "v10",
            "v10.1": "v10.1",
            "v10.2": "v10.2"}
FOUR = ('main_left', 'main_right', 'tail_left', 'tail_right')
RIGHT = ('main_right',)
THREE = ('saddle', 'ring', 'speckle')
HEAT = 'Model/HeatmapCNN/network.pt'
MOSE = 'MoSE3/weights'
PILOTS = ('pilot_evaluated_20261125', 'pilot_precise_evaluated_20261125',
          'pilot_regression_evaluated_20261125')


@dataclass(frozen=True)
class Plan:
    name: str
    family: str
    method: str
    source: str
    original: str
    extension: str
    weights: tuple = ()
    identities: tuple = FOUR
    queries: bool = False

    def record(self):
        result = asdict(self)
        result.update(
            cameras=('v11 动态多机，至少两台' if self.family == 'black' else
                     'v1/v2 原图扩展可显式选择两个及以上的相机' if self.name in ('v1','v2') else
                     '原生单机，多机须同步并独立标定' if self.identities == THREE else
                     '原专有跟踪链固定四机，新增独立三角化支持任意两台及以上'),
            training='关联原拍摄段的训练权重，不作独立盲测' if HEAT in self.weights else '不依据重放推断训练集独立性',
            verification='本清单说明执行路径，运行须另查本次日志',
        )
        if self.name == 'v6':
            result['required_status'] = 'validated'
            result['excluded_pilots'] = list(PILOTS)
        result['output'] = ('black/' if self.family == 'black' else
                            'co/、boots/、next/ 中本版本方法对应的子目录' if self.family == 'clips' else
                            '逐点跟踪.csv、逐点三维.csv 和 measurements.npz')
        result['criteria'] = ('黑点独立口径' if self.family == 'black' else
                              '模型可见预测，不含物理身份复核' if self.name in ('v1','v7','v7.1','v7.2','v7.4') else
                              '三种图案的原图局部观测' if self.family == 'board' else
                              '原算法已识别的物理身份逐帧观测')
        return result


PLANS = {}


def add(name, family, method, source, original, extension, *weights, ids=FOUR, queries=False):
    if name in PLANS:
        raise ValueError('重复版本 ' + name)
    PLANS[name] = Plan(name, family, method, source, original, extension, weights, ids, queries)


XYZ = '本次逐点观测的多视角三角测量'
QUERY = '本次原图重新确定查询点，逐帧重放和逐点三角测量'
add('v1', 'mose', 'MoSE3 固定参考、六帧窗口与一个重叠帧',
    'v1/programs/track_sequence.py', '手动指定单点的时间窗口跟踪',
    QUERY + '，重新计算窗口位置，三维只用图内且可见性对数大于零的预测，完整原始值另存', MOSE, ids=RIGHT, queries=True)
add('v2', 'scan', '方形白孔与四标记共面几何', 'v2/programs/marker_detector.py',
    '单图扫描和身份判断', '按物理身份逐帧连接并三角测量，不补断点', ids=RIGHT)
for ver, file, description in (
    ('v2.1', 'run_auto.py', '自动参考与正反关联'),
    ('v3', 'run_auto.py', '自动初始化和分块关联'),
    ('v3.1', 'run_auto_propagation.py', '已识别参考传播'),
    ('v4', 'run_v4.py', '中心及边界关联'),
    ('v4.1', 'run_v4.py', '同图缓存与运行缓存'),
    ('v4.2', 'run_v4.py', '并行扫描和二维前向'),
    ('v5', 'run_v5.py', '四身份独立参考与唯一匹配'),
):
    add(ver, 'native', 'MoSE3 ' + description, f'{ver}/programs/{file}', '原生逐点跟踪', XYZ,
        MOSE, ids=FOUR if ver == 'v5' else RIGHT)
add('v6', 'native', 'PoseModel 与光流身份验证', 'v6/programs/replay.py',
    '四点跟踪，正式版须有已验证模型', XYZ, 'v6/models/<validated>')
add('v7', 'clips', 'CoTracker3', PACKAGES['v7'] + '/programs/run.py',
    '指定四点的片段跟踪', '本次原图重新确定查询点，逐帧重放和逐点三角测量',
    'Model/CoTracker3/scaled_online.pth', queries=True)
add('v7.1', 'clips', 'BootsTAPIR', PACKAGES['v7.1'] + '/programs/run.py',
    '指定四点的片段跟踪', '本次原图重新确定查询点，逐帧重放和逐点三角测量',
    'Model/BootsTAPIR/causal_bootstapir_checkpoint.pt', queries=True)
add('v7.2', 'clips', 'TAPNext++', PACKAGES['v7.2'] + '/programs/run.py',
    '指定四点的片段跟踪', '本次原图重新确定查询点，逐帧重放和逐点三角测量',
    'Model/TAPNext++/tapnextpp_512.ckpt', queries=True)
add('v7.3', 'clips', '三种跟踪器各自触发原图灰度精测', PACKAGES['v7.3'] + '/programs/run.py',
    '三路片段精测比较', '本次原图重新确定查询点，逐帧重放和逐点三角测量，三条路线独立输出',
    'Model/CoTracker3/scaled_online.pth', 'Model/BootsTAPIR/causal_bootstapir_checkpoint.pt', 'Model/TAPNext++/tapnextpp_512.ckpt', queries=True)
add('v7.4', 'board', 'CoTracker3 三标记在线跟踪', PACKAGES['v7.4'] + '/programs/run.py',
    '单机三类标记的初始跟踪', '重新点选，增加同步多机逐点重建，单机明确深度不可观测',
    'Model/CoTracker3/scaled_online.pth', ids=THREE, queries=True)
add('v7.5', 'board', '在线跟踪与三类原图光度定位', PACKAGES['v7.5'] + '/programs/run.py',
    '给定跟踪位置的三类标记光度测量', '重新点选，增加同步多机逐点重建，单机明确深度不可观测',
    'Model/CoTracker3/scaled_online.pth', ids=THREE, queries=True)
add('v8', 'heat', '热图与原图灰度测点，单帧几何分配', PACKAGES['v8'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.1', 'heat', '灰度测点和跨帧唯一路径', PACKAGES['v8.1'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.2', 'heat', '原图梯度边缘定位', PACKAGES['v8.2'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.3', 'heat', '整组测量并行', PACKAGES['v8.3'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.4', 'heat', '逐相机拆分测量', PACKAGES['v8.4'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.5', 'heat', '顺序逐帧输出', PACKAGES['v8.5'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.6', 'heat', '顺序逐帧解析雅可比', PACKAGES['v8.6'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.7', 'heat', '逐相机并行与解析雅可比', PACKAGES['v8.7'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.8', 'heat', '逐峰并行', PACKAGES['v8.8'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.9', 'heat', '逐峰并行及并发身份初始化', PACKAGES['v8.9'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.10', 'heat', '整段独立光度对称中心', PACKAGES['v8.10'] + '/programs/run.py',
    '已有身份坐标的对称中心测量', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.11', 'heat', '逐帧光度对称中心', PACKAGES['v8.11'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.12', 'heat', '背景斜率联合估计，未采用试验', PACKAGES['v8.12'] + '/programs/run.py',
    '已有身份坐标的斜坡背景联合拟合，未采用', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v8.13', 'heat', '对称中心与几何并发', PACKAGES['v8.13'] + '/programs/run.py',
    '飞机四点测量与几何求解', '独立标定与本次原图刚体初始化，独立逐点重建',
    'Model/HeatmapCNN/network.pt')
add('v9', 'ellipse', 'EllipseNet 全窗', PACKAGES['v9'] + '/programs/run.py',
    '给定候选的椭圆网络测量和四点几何', '本次原图重新推理热图与刚体，逐点重建。EllipseNet 由合成图训练，前级热图权重共用',
    'Model/HeatmapCNN/network.pt', 'Model/EllipseNet/network.pt')
add('v9.1', 'ellipse', 'EllipseNet 连通区域', PACKAGES['v9.1'] + '/programs/run.py',
    '给定候选的椭圆网络测量和四点几何', '本次原图重新推理热图与刚体，逐点重建。EllipseNet 由合成图训练，前级热图权重共用',
    'Model/HeatmapCNN/network.pt', 'Model/EllipseNet/network.pt')
add('v10', 'outline', '双向求解背面可见机位的轮廓姿态', PACKAGES['v10'] + '/programs/run.py',
    '用轮廓补充飞机姿态', '从本次原图测点和建立轮廓模型。名义搜索线来自本版本源码，按本次图像重新拟合，轮廓不计逐点实测',
    'Model/HeatmapCNN/network.pt')
add('v10.1', 'outline', '四视角轮廓姿态', PACKAGES['v10.1'] + '/programs/run.py',
    '用轮廓补充飞机姿态', '从本次原图测点和建立轮廓模型。名义搜索线来自本版本源码，按本次图像重新拟合，轮廓不计逐点实测',
    'Model/HeatmapCNN/network.pt')
add('v10.2', 'outline', '对称中心及轮廓分列姿态', PACKAGES['v10.2'] + '/programs/run.py',
    '对称中心与轮廓姿态合并', '从本次原图测点和建立轮廓模型。名义搜索线来自本版本源码，按本次图像重新拟合，轮廓不计逐点实测',
    'Model/HeatmapCNN/network.pt')
add('v11', 'black', '纯黑点独立重建', 'flightlab/black/black_run.py',
    '纯黑点跟踪与重建', '独立转发至黑点专用链路，拒绝历史版本输入', ids=())
