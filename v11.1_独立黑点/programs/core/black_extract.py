"""v11.1 原图批处理。每一批只含开发或留出的一类帧，各批之间允许释放公共计算锁。"""
import argparse
import json
import os
import time
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
from black_data import ROOT, CAMERAS, FRAMES, Record, blocks, holdout, checked, report, stamp
from black_prepare import initialize, usage


def partitions(length):
    if length < 1:
        raise ValueError('批量大小必须为正')
    return [part[i:i+length].tolist() for part in blocks(FRAMES)
            for i in range(0, len(part), length)]


def start(args):
    log = Record('v11.1_独立黑点', '原图', args)
    jobs = partitions(args.batch)
    initialize(args, log)
    plan = dict(input_root=Path(args.input).resolve(strict=True), cameras=CAMERAS, jobs=jobs,
                workers=args.workers, opened=stamp(), version='v11.1', length=args.batch)
    report(log.path/'acquisition_plan.json', plan)
    log.event('原图任务已就绪', batches=len(jobs))
    return log.path


def inspect(job):
    plan = checked(Path(job)/'acquisition_plan.json')
    config = json.loads(plan.read_text(encoding='utf8'))
    if (config['version'] != 'v11.1' or tuple(config['cameras']) != CAMERAS
            or config['jobs'] != partitions(config['length'])):
        raise ValueError('原图批次版本、相机或分段配置不一致')
    if not (plan.parent/'native'/'peaks.so').is_file():
        raise FileNotFoundError('此轮未独立构建暗峰库')
    return plan.parent, config


def extract(job, n):
    base, cfg = inspect(job)
    if not 0 <= n < len(cfg['jobs']):
        raise IndexError('子批次越界')
    os.environ['FLIGHTLAB_NATIVE_DIR'] = str(base/'native')
    from detect import run as measure
    from detect_static import run as compare
    from verify_fast_build import LIBRARY
    if LIBRARY.parent != base/'native':
        raise ValueError('原生库必须由本次任务独立构建')
    frames = cfg['jobs'][n]
    if holdout(frames).any() != holdout(frames).all():
        raise ValueError('开发和留出不可混成一批')
    name = f'{n:03d}'
    raw, static = base/('raw_'+name), base/('static_'+name)
    root = (ROOT/Path(cfg['input_root'])).resolve(strict=True)
    workers = int(cfg['workers'])
    began = stamp()
    t0 = time.perf_counter()
    before = usage()
    with (base/('batch_'+name+'.log')).open('x', encoding='utf8') as fp, redirect_stdout(fp):
        measure(frames, workers, '独立原图', 'moment', raw, root, 'native', True)
        t1 = time.perf_counter()
        compare(raw, base/'scene', workers, static, root)
    after = usage()
    t2 = time.perf_counter()
    for folder in (raw, static):
        done = json.loads((folder/'pipeline_complete.json').read_text(encoding='utf8'))
        if not done['completed'] or done['images'] != len(frames)*len(CAMERAS):
            raise RuntimeError('批次记录不完整')
    result = dict(batch=n, frames=frames, images=len(frames)*len(CAMERAS),
                  began=began, ended=stamp(), detection_seconds=t1-t0, comparison_seconds=t2-t1,
                  usage={k:after[k]-value for k, value in before.items()},
                  raw=raw.name, static=static.name)
    report(base/('batch_'+name+'.json'), result)
    print(stamp(), n, frames[0], frames[-1], result['images'], round(t2-t0, 3), flush=True)
    return result


def index(job):
    base, cfg = inspect(job)
    parts = []
    offset = 0
    for i, frames in enumerate(cfg['jobs']):
        summary = json.loads((base/f'batch_{i:03d}.json').read_text(encoding='utf8'))
        if frames != summary['frames'] or summary['batch'] != i:
            raise ValueError('结果清单顺序错误')
        path = checked(base/summary['raw']/'pipeline_complete.json')
        count = int(json.loads(path.read_text(encoding='utf8'))['candidates'])
        parts.append(dict(**summary, raw_start=offset, raw_count=count))
        offset += count
    if not np.array_equal(np.concatenate([p['frames'] for p in parts]), FRAMES):
        raise ValueError('原图处理未覆盖所有时刻')
    target = base/'static'
    target.mkdir()
    report(target/'configuration.json', dict(cameras=CAMERAS, frames=FRAMES, parts=parts))
    report(target/'pipeline_complete.json', dict(completed=True, batches=len(parts),
           images=len(FRAMES)*len(CAMERAS), closed=stamp(),
           detection_seconds=sum(p['detection_seconds'] for p in parts),
           comparison_seconds=sum(p['comparison_seconds'] for p in parts)))
    print('原图批次全部核对完成', target, flush=True)
    return target


def arguments(p):
    p.add_argument('--input', type=Path, default=ROOT/'input')
    p.add_argument('--camera-source', type=Path, required=True)
    p.add_argument('--regions', type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--landmarks', type=Path)
    choice.add_argument('--reference-camera', choices=CAMERAS)
    p.add_argument('--workers', type=int, choices=range(1, 9), default=6)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--output', type=Path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    arguments(sub.add_parser('start'))
    for mode in ('extract', 'index'):
        q = sub.add_parser(mode)
        q.add_argument('job', type=Path)
        if mode == 'extract':
            q.add_argument('number', type=int)
    a = parser.parse_args()
    if a.stage == 'start':
        start(a)
    elif a.stage == 'extract':
        extract(a.job, a.number)
    else:
        index(a.job)
