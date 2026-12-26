"""v11.1 全幅黑点测量。计时、帧序和候选都按真实图像保存。"""
import argparse
import csv
import json
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from detect_spots import ALPHA, CAMS, COLUMNS, OCTAVES, ROOT, STATUS, read_gray, localize, noise_level
from detect_moments import moments


VERSION = 'v11.1_全幅暗斑'
BASE = ROOT/'flightlab'/'work'/'black11'/'learning'
CHINA = timezone(timedelta(hours=8))


def now():
    return datetime.now(CHINA).isoformat(timespec='microseconds')


def save(path, data):
    with path.open('x', encoding='utf-8') as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2, allow_nan=False)


def acquisition(input_root):
    stamps = {}
    for cam, name in enumerate(CAMS):
        with (input_root/name/'frames.csv').open(encoding='utf-8-sig') as fp:
            for row in csv.DictReader(fp):
                f = int(row['index'])
                if not 135 <= f <= 870:
                    continue
                if (f, cam) in stamps or row['file'] != f'frame_{f:06d}.bmp':
                    raise ValueError('输入图像序号不一致')
                stamps[f, cam] = int(row['timestamp'])
    if len(stamps) != 736*len(CAMS):
        raise ValueError('采集时间不完整')
    return stamps


def held(frame):
    return (frame-135)//16 % 5 == 2


OUTPUT = COLUMNS[:-2]+('gray_sample', 'contrast_sample', 'quality_sample')+COLUMNS[-2:]


def measure(task, input_root, method, engine, dense):
    if engine == 'native':
        from verify_fast_spots import seeds
    elif engine == 'python':
        from detect_spots import seeds
    else:
        raise ValueError('未知极值实现')
    frame, cam = task
    start = perf_counter()
    image = read_gray(frame, cam, input_root)
    read = perf_counter()
    noise = noise_level(image)
    spots, threshold = seeds(image, noise, dense=dense)
    found = perf_counter()
    if method == 'moment':
        record = moments(image, spots, noise)
    elif method == 'fit':
        record = np.empty((len(spots), len(COLUMNS)))
        for i, seed in enumerate(spots):
            record[i] = localize(image, seed, noise)
    else:
        raise ValueError('未知测量方法')
    # 拟合的连续光度可以超出相机量程，原图双线性采样值和模型值分列记录。
    ok = record[:, -2] == 0
    u, v = record[ok, 6:8].T
    x, y = u.astype(int), v.astype(int)
    dx, dy = u-x, v-y
    raw = ((1-dx)*(1-dy)*image[y, x]+dx*(1-dy)*image[y, x+1]
           +(1-dx)*dy*image[y+1, x]+dx*dy*image[y+1, x+1])
    contrast = record[ok, 11]+record[ok, 12]-raw
    quality = contrast/np.maximum(noise, record[ok, 14])
    extra = np.full((len(record), 3), np.nan)
    extra[ok] = np.column_stack((raw, contrast, quality))
    rows = np.column_stack((record[:, :-2], extra, record[:, -2:]))
    end = perf_counter()
    return frame, cam, noise, threshold, rows, read-start, found-read, end-found


def package(tasks, stamps, rows):
    frames, cams = np.array(tasks, dtype=np.int32).T
    counts = np.array([len(r) for r in rows], dtype=np.int64)
    start = np.cumsum(counts)-counts
    # 逐图转移列数据并释放已转移的批次，不同时保存两份完整多机观测。
    block = np.empty((len(OUTPUT), counts.sum()), dtype=float)
    for i, (offset, count) in enumerate(zip(start, counts)):
        block[:, offset:offset+count] = rows[i].T
        rows[i] = None
    rec = dict(zip(OUTPUT, block))
    values = dict(index_frame=frames, index_cam=cams, index_start=start, index_count=counts,
                  index_holdout=held(frames), index_timestamp=np.array([stamps[t] for t in tasks]),
                  frame=np.repeat(frames, counts), cam=np.repeat(cams, counts),
                  xy=np.column_stack([rec['x'], rec['y']]),
                  xy_moment=np.column_stack([rec['moment_x'], rec['moment_y']]),
                  xy_seed=np.column_stack([rec['seed_x'], rec['seed_y']]),
                  fit_ok=rec['status'] == 0, status=rec['status'].astype(np.uint8),
                  nfev=rec['nfev'].astype(np.int16))
    for key in ('scale', 'response', 'minor', 'major', 'angle', 'gray', 'contrast',
                'quality', 'rms', 'sigma_x', 'sigma_y', 'cov_xy'):
        values[key] = rec[key]
    values.update(gray_model=rec['gray'], gray=rec['gray_sample'],
                  contrast_sample=rec['contrast_sample'], quality_sample=rec['quality_sample'],
                  gray_model_in_range=(rec['gray'] >= 0) & (rec['gray']+rec['contrast'] <= 255))
    return values


def validate(archive, values):
    with np.load(archive, allow_pickle=False) as fp:
        for key in values:
            if not np.array_equal(fp[key], values[key], equal_nan=True):
                raise ArithmeticError(f'写入读回不一致 {key}')
    ok = values['fit_ok']
    xy = values['xy']
    if not np.array_equal(np.isfinite(xy).all(axis=1), ok):
        raise ArithmeticError('光度定位状态与中心不一致')
    if not np.isfinite(values['xy_seed']).all():
        raise ArithmeticError('暗斑种子含非有限量')
    if np.any((xy[ok] < 0) | (xy[ok] >= [4096, 3000])):
        raise ArithmeticError('光度位置越界')
    if np.any(values['minor'][ok] > values['major'][ok]) or np.any(values['minor'][ok] <= 0):
        raise ArithmeticError('半高椭圆尺寸错误')
    if values['index_count'].sum() != len(ok):
        raise ArithmeticError('图像与候选数不一致')


def new_result(version, name, destination):
    """只创建全新的结果目录。合并运行由主入口明确提供，不通过任何历史指针查找。"""
    out = BASE/version/'results'/name if destination is None else Path(destination)
    out = out.resolve()
    if not out.is_relative_to((ROOT/'flightlab'/'work'/'black11').resolve(strict=True)):
        raise ValueError('输出不在当前项目范围内')
    out.mkdir(parents=True, exist_ok=False)
    return out


def run(frames, workers, label, method, destination=None, input_root=ROOT/'input', engine='native', dense=True):
    input_root = Path(input_root).resolve(strict=True)
    process = partial(measure, input_root=input_root, method=method, engine=engine, dense=dense)
    tasks = [(f, c) for f in frames for c in range(len(CAMS))]
    stamps = acquisition(input_root)
    timestamp = datetime.now(CHINA).strftime('%Y%m%d_%H%M%S_%f')
    prefix = f'frame_{frames[0]:06d}-frame_{frames[-1]:06d}'
    out = new_result(VERSION, f'{prefix}_{VERSION}_{method}_{engine}_{label}_{timestamp}', destination)
    archive, logs = out/'artifacts', out/'background'
    archive.mkdir(parents=True)
    logs.mkdir()
    start = now()
    print(start, out, flush=True)
    config = dict(version=VERSION, mode=label, method=method, engine=engine, dense=dense, started=start, workers=workers,
                  frames=frames, cameras=CAMS, input_root=str(input_root), expected_images=len(tasks),
                  held_frames=[f for f in frames if held(f)], octaves=OCTAVES, noise_alpha=ALPHA,
                  input='各相机原始灰度 BMP 及 frames.csv。无训练数据、先验位姿或预定区域。',
                  xy='左上角零基像素。xy 为光度中心，xy_moment 为暗灰度矩，xy_seed 为尺度空间局部峰。',
                  axes='minor 和 major 是半高短长直径，angle 为短轴相对图像正横轴向下为正的角度。',
                  gray='gray 为中心原始像素双线性取样，gray_model 为未裁剪的连续拟合亮度。contrast_sample、quality_sample 使用原图中心亮度。',
                  quality='拟合振幅除以灰度残差和噪声二者的较大值，高者证据强。sigma 为局部雅可比线性化尺度。',
                  status=STATUS)
    save(out/'configuration.json', config)
    clock = perf_counter()
    rows = []
    zero = 0
    with (logs/'events.jsonl').open('x', encoding='utf-8') as stream:
        def event(name, **extra):
            row = dict(stage=name, time=now(), elapsed=perf_counter()-clock,
                       completed_images=len(rows), expected_images=len(tasks), **extra)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
            stream.flush()
            print(row, flush=True)
        try:
            event('原图读取与暗斑测量')
            with (archive/'逐图测量.csv').open('x', encoding='utf-8-sig', newline='') as fp:
                writer = csv.writer(fp)
                writer.writerow(['帧号', '相机', '采集时钟', '留出', '原始候选', '光度有解', '灰度噪声', '检测门限',
                                 '读图秒', '尺度空间秒', '拟合秒', '汇集北京时间'])
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    for task, res in zip(tasks, pool.map(process, tasks)):
                        f, c, noise, threshold, data, read, detect, fit = res
                        if (f, c) != task or data.shape[1] != len(OUTPUT):
                            raise ValueError('图像或候选序号不一致')
                        rows.append(data)
                        nfit = int((data[:, -2] == 0).sum())
                        zero += int(len(data) == 0)
                        writer.writerow([f, CAMS[c], stamps[task], int(held(f)), len(data), nfit,
                                         noise, threshold, read, detect, fit, now()])
                        if len(rows) % 32 == 0 or len(rows) in (1, len(tasks)):
                            fp.flush()
                            event('暗斑候选', frame=f, cam=c, points=len(data), solved=nfit)
            elapsed = perf_counter()-clock
            if len(rows) != len(tasks):
                raise RuntimeError('图像未全部处理')
            event('保存和逐项复核')
            values = package(tasks, stamps, rows)
            path = archive/'candidates.npz'
            np.savez_compressed(path, **values)
            validate(path, values)
            group = values['fit_ok']
            report = dict(version=VERSION, started=start, finished=now(), method=method, mode=label, completed=True,
                          images=len(rows), empty_images=zero, expected_images=len(tasks),
                          frames=len(frames), candidates=len(group), fitted=int(group.sum()),
                          measurement_seconds=elapsed, images_per_second=len(tasks)/elapsed,
                          status_counts=np.bincount(values['status'], minlength=len(STATUS)).tolist(),
                          wall_seconds=perf_counter()-clock)
            save(out/'pipeline_complete.json', report)
            event('完成', report=report)
        except BaseException as exc:
            event('失败', error=str(exc))
            raise
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['sample', 'pilot', 'full'])
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--method', choices=['moment', 'fit'], required=True)
    parser.add_argument('--output', type=Path, help='新建的完整结果目录，不能与之前结果重名')
    parser.add_argument('--input', type=Path, default=ROOT/'input', help='多机图像与采集清单根目录')
    parser.add_argument('--engine', choices=['native', 'python'], default='native')
    parser.add_argument('--scale-grid', choices=['dense', 'sampled'], default='dense')
    args = parser.parse_args()
    if args.mode == 'sample':
        frames = [135]
    elif args.mode == 'pilot':
        frames = list(range(135, 167))
    else:
        frames = list(range(135, 871))
    if args.mode != 'full' and any(held(f) for f in frames):
        raise ValueError('开发图误含留出时间')
    run(frames, args.workers, args.mode, args.method, args.output, args.input, args.engine, args.scale_grid == 'dense')
