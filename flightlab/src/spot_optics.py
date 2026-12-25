"""v8.10_对称中心。固定热图候选及物理身份，直接由当前原图的对称光强估计中心。"""
import argparse
import csv
import json
import struct
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

import recording
from recording import Session, now, save, table, ticks
from tracks import LAB, CAMS, FRAMES, MARKS, files

VERSION = 'v8.10_对称中心'
N_ANGLE, N_RADIAL = 48, 16
# 每个方向只用半周。半径平方等距的中点求积在椭圆内对应等面积权重。
angle = np.pi*(np.arange(N_ANGLE)+.5)/N_ANGLE
basis = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
radii = np.sqrt((2*np.arange(N_RADIAL)+1)/N_RADIAL)
QUAD = (basis[:, None, :]*radii[None, :, None]).reshape(-1, 2)


class OppositePixels:
    """计算配对像素的亮度差及其对中心位置的解析导数。"""

    def __init__(self, gray, offsets):
        self.gray = gray
        self.offsets = np.stack((offsets, -offsets), axis=0)
        self.key = None
        self.derivative = None

    def residual(self, z):
        x, y = (self.offsets+z).transpose(2, 0, 1)
        i, j = x.astype(np.int32), y.astype(np.int32)
        dx, dy = x-i, y-j
        a, b = self.gray[j, i], self.gray[j, i+1]
        c, d = self.gray[j+1, i], self.gray[j+1, i+1]
        # 用同一双线性插值多项式求亮度和导数。
        cross = d+a-b-c
        gx, gy = b-a+cross*dy, c-a+cross*dx
        level = a+(c-a)*dy+gx*dx
        self.derivative = np.column_stack((gx[0]-gx[1], gy[0]-gy[1]))
        self.key = z.copy()
        return level[0]-level[1]

    def jacobian(self, z):
        if not np.array_equal(z, self.key):
            self.residual(z)
        return self.derivative.copy()


def fit(gray, center, diameters, angle_deg):
    """椭圆投影在中心对称散焦或匀速直线拖影下仍关于中心反演对称。"""
    im = np.asarray(gray, dtype=np.float64)
    p = np.asarray(center, dtype=np.float64)
    d = np.asarray(diameters, dtype=np.float64)
    if im.ndim != 2 or p.shape != (2,) or d.shape != (2,):
        raise ValueError('需要单通道图像、二维初始中心和两个轴长')
    if not np.isfinite([*p, *d, angle_deg]).all() or np.any(d <= 0):
        raise ValueError('无效初始椭圆')
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    axes = .5*d[:, None]*np.array([[c, s], [-s, c]])
    # 用两倍椭圆面积同时覆盖亮区和边缘。搜索域以初始椭圆的外接矩形为界。
    # 若邻近画幅边界，中心与偏移量各占剩余余量的一半，所有迭代使用相同像素对。
    limits = np.minimum(p, np.array(im.shape[::-1])-1.-p)
    room = np.minimum(limits/2, np.linalg.norm(axes, axis=0))
    shift = (QUAD*(.5*d))@np.array([[c, s], [-s, c]])
    offsets = shift[(abs(shift) < limits-room).all(axis=1)]
    if len(offsets) < 2 or np.any(room <= 0):
        raise ArithmeticError('对称像元覆盖不足')
    # 单位范数 Haar 对角差的噪声方差与独立像元相同。量化步长为一个灰阶。
    even = im[:im.shape[0]//2*2, :im.shape[1]//2*2]
    hh = (even[::2, ::2]-even[1::2, ::2]-even[::2, 1::2]+even[1::2, 1::2])/2.
    noise = max(np.median(abs(hh-np.median(hh)))/.6744897502, 1/np.sqrt(12.))
    # 对称差包含两次测量噪声。平滑绝对值损失降低局部反光的影响，不对观测点做筛选。
    objective = OppositePixels(im, offsets)
    result = least_squares(objective.residual, p, jac=objective.jacobian,
                           bounds=(p-room, p+room), loss='soft_l1', f_scale=np.sqrt(2.)*noise,
                           xtol=1e-7, ftol=1e-7, max_nfev=80)
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError(f'中心求解失败 {result.message}')
    if result.active_mask.any() or np.linalg.matrix_rank(result.jac) != 2:
        raise ArithmeticError('拟合触界或中心不可辨识')
    return result.x, (len(offsets), noise, result.nfev, result.cost/len(offsets),
                      np.linalg.norm(result.fun)/np.sqrt(len(result.fun)))


def source_data(src):
    src = src.resolve(strict=True)
    if src.parent != LAB/'v8.4'/'results':
        raise ValueError('需要原始 v8.4 结果目录')
    config = json.loads((src/'configuration.json').read_text())
    done = json.loads((src/'pipeline_complete.json').read_text())
    if not done['completed'] or done['completed_images'] != len(FRAMES)*len(CAMS):
        raise ValueError('输入阶段未完成')
    if config['version'] != 'v8.4' or config['cameras'] != CAMS or config['identities'] != MARKS:
        raise ValueError('相机、身份或版本不一致')
    with np.load(src/'association.npz') as inp:
        ref = inp['obs']
        geometry = {key: inp[key] for key in ('T', 'P', 'body')}
    if ref.shape != (len(FRAMES), len(CAMS), len(MARKS), 2):
        raise ValueError('输入数组形状不符')
    if not np.array_equal(np.isfinite(ref[..., 0]), np.isfinite(ref[..., 1])):
        raise ValueError('坐标缺项')
    with (src/'measurements.jsonl').open() as fp:
        proposals = [json.loads(line) for line in fp]
    if [p['frame'] for p in proposals] != FRAMES.tolist():
        raise ValueError('候选记录帧号不符')
    return ref, proposals, geometry


def window(cam, frame, x, y):
    """读取绝对 64 像素网格及周围八格，不翻写或重采样原图。"""
    w, h, cell = 4096, 3000, 64
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError('原图坐标越界')
    x0, y0 = int(x//cell)*cell, int(y//cell)*cell
    left, top = max(x0-cell, 0), max(y0-cell, 0)
    right, bottom = min(x0+2*cell, w), min(y0+2*cell, h)
    with files(cam, frame).open('rb') as fp:
        head = fp.read(1078)
        spec = struct.unpack_from('<2sI4xIIiiHHI', head)
        if spec != (b'BM', w*h+1078, 1078, 40, w, h, 1, 8, 0):
            raise ValueError('不是原始 8 位灰度 BMP')
        palette = np.frombuffer(head, dtype=np.uint8, offset=54).reshape(256, 4)
        if not np.array_equal(palette[:, :3], np.repeat(np.arange(256)[:, None], 3, axis=1)):
            raise ValueError('非线性调色板')
        fp.seek(1078+(h-bottom)*w)
        raw = np.frombuffer(fp.read((bottom-top)*w), dtype=np.uint8).reshape(bottom-top, w)
    return raw[::-1, left:right].copy(), np.array([left, top], dtype=float)


def measure_frame(task):
    i, frame, coords, proposal, stamps, relative = task
    at, t0 = now(), perf_counter()
    if proposal['timestamp'] != stamps.tolist():
        raise ValueError(f'原始时间戳错位 {frame}')
    rows = []
    for c, k in np.argwhere(np.isfinite(coords[..., 0])):
        point_at, t1 = now(), perf_counter()
        x, y = coords[c, k]
        initial, = [q for q in proposal['points'][c] if q[1:3] == [x, y]]
        im, origin = window(CAMS[c], frame, x, y)
        t2 = perf_counter()
        try:
            pos, quality = fit(im, coords[c, k]-origin, initial[3:5], initial[5])
        except (ValueError, ArithmeticError) as exc:
            raise ArithmeticError(f'帧 {frame} 机位 {CAMS[c]} 身份 {MARKS[k]}') from exc
        t3 = perf_counter()
        rows.append([frame, CAMS[c], MARKS[k], stamps[c], relative[c],
                     *initial, *(pos+origin), *quality, point_at, now(), t2-t1, t3-t2])
    return i, rows, [frame, at, now(), perf_counter()-t0, len(rows)]


def measure(log, ref, proposals, geometry, workers):
    stamps, relative = ticks()
    out = np.full_like(ref, np.nan)
    rows, times = [], []
    start = perf_counter()
    tasks = ((i, int(f), ref[i], proposals[i], stamps[i], relative[i]) for i, f in enumerate(FRAMES))
    # 使用独立启动的工作进程，避免在日志监测线程运行时直接派生其内存。
    # 按原始帧序汇集全部观测，不因进程返回顺序而改变身份。
    with ExitStack() as stack:
        if workers == 1:
            sequence = map(measure_frame, tasks)
        else:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')))
            sequence = pool.map(measure_frame, tasks)
        for i, group, timing_row in sequence:
            if i != len(times):
                raise ValueError('测量结果顺序不一致')
            for row in group:
                out[i, CAMS.index(row[1]), MARKS.index(row[2])] = row[13:15]
            rows.extend(group)
            times.append(timing_row)
            if i % 16 == 0 or i == len(FRAMES)-1:
                log.update(completed_images=len(rows), frame=int(FRAMES[i]))
                print(now(), FRAMES[i], len(rows))
    elapsed = perf_counter()-start
    if not np.array_equal(np.isfinite(out), np.isfinite(ref)):
        raise ArithmeticError('有效点集合变化')
    np.savez(log.out/'association.npz', obs=out, **geometry)
    table(log.art/'对称中心.csv',
          '帧号,相机,身份,采集时间戳,相对秒,热峰,原始x,原始y,短轴,长轴,短轴角度,梯度轮廓RMS,对比度,对称x,对称y,像元对数,噪声,迭代数,平均代价,对称灰度差RMS,开始北京时间,完成北京时间,读取秒,估计秒'.split(','), rows)
    table(log.art/'逐帧测量时间.csv', ['帧号', '开始北京时间', '完成北京时间', '耗时秒', '有效点数'], times)
    timing = dict(workers=workers, points=len(rows), frames=len(FRAMES), seconds=elapsed, read_seconds=sum(r[-2] for r in rows),
                  fit_seconds=sum(r[-1] for r in rows), failed=0, full_pipeline=False,
                  scope='仅含已知身份下的原图读取、中心拟合及进度记录。seconds 包含进程启动及回收。读取和估计用时为各任务累计，未计网络、身份识别和三维解算。')
    save(log.out/'recognition_complete.json', timing)
    return out, timing


def verify(log, ref):
    with np.load(log.out/'association.npz') as inp:
        out = inp['obs']
    if not np.array_equal(out, ref, equal_nan=True):
        raise ArithmeticError('数组读回结果不一致')
    check = np.full_like(out, np.nan)
    with (log.art/'对称中心.csv').open(encoding='utf-8-sig') as fp:
        for row in csv.DictReader(fp):
            i = int(row['帧号'])-int(FRAMES[0])
            c, k = CAMS.index(row['相机']), MARKS.index(row['身份'])
            if not 0 <= i < len(FRAMES) or np.isfinite(check[i, c, k]).any():
                raise ArithmeticError('身份重复或帧号越界')
            check[i, c, k] = float(row['对称x']), float(row['对称y'])
    if not np.array_equal(out, check, equal_nan=True):
        raise ArithmeticError('逐点坐标表与输出数组不一致')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='v8.4 完整结果目录')
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=1, help='原图测量进程数')
    args = parser.parse_args()
    src = args.source.resolve(strict=True)
    recording.LAB = LAB/'work'/'learning_r2'/'formal'
    ref, proposals, geometry = source_data(src)
    with Session(VERSION, '逐点原图定位', int(np.isfinite(ref[..., 0]).sum())) as log:
        with log.stage('原图中心测量'):
            save(log.out/'configuration.json', dict(version=VERSION, source=str(src.relative_to(LAB)),
                 cameras=CAMS, identities=MARKS, workers=args.workers, angle_count=N_ANGLE, radial_count=N_RADIAL,
                 units='左上角零基像素', scope='使用前级网络的身份和梯度轮廓。只重测中心，不更新相机和机体构型。'))
            obs, timing = measure(log, ref, proposals, geometry, args.workers)
        with log.stage('逐项读回'):
            verify(log, obs)
        print(timing)


if __name__ == '__main__':
    main()
