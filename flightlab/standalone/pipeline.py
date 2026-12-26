"""单次隔离环境中的执行器。创建后不接受来自先前运行的坐标或候选。"""
from pathlib import Path
import os
import csv
import json
import sys
import subprocess
import cv2
import numpy as np
from catalogue import BASE, LAB, AIR, PLANS
from reconstruction import calibration, export, save, now


def clock(root, frames):
    times = np.empty((len(frames), len(AIR)), np.int64)
    for j, cam in enumerate(AIR):
        records = {}
        with (root/cam/'frames.csv').open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                i = int(row['index'])
                if i not in frames:
                    continue
                if row['file'] != f'frame_{i:06d}.bmp' or i in records:
                    raise ValueError('帧清单不一致')
                records[i] = int(row['timestamp'])
        if list(records) != list(frames):
            raise ValueError('时间戳缺失或顺序错误')
        times[:, j] = list(records.values())
    if len(times) > 1:
        diff = np.diff(times, axis=0)
        if np.min(diff) <= 0 or np.any(np.ptp(times - times[0], axis=1) * 2 >= np.min(diff)):
            raise ValueError('四路采集时间存在错帧风险')
    return times


def image(cam, frame):
    path = Path(os.environ['HISTORICAL_INPUT'])/cam/f'frame_{frame:06d}.bmp'
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != (3000, 4096) or raw.dtype != np.uint8:
        raise ValueError('需要原始 4096×3000 灰度图 ' + str(path))
    return raw


def invoke(plan, job, frames):
    ver = BASE/plan.name
    name = f'frame_{frames[0]:06d}-frame_{frames[-1]:06d}_{plan.name}_独立重建'
    if plan.name == 'v6' and job['trial']:
        name += '_试跑_'+job['model_name']
    folder = ver/'tmp'/name
    args = ['--input-root', job['input'], '--workers', str(job['workers'])]
    if plan.name in ('v2.1', 'v3', 'v3.1'):
        args += ['--name', name]
    elif plan.name in ('v4', 'v4.1', 'v4.2', 'v5'):
        folder = ver/'results'/name
        args += ['--run-dir', str(folder)]
    elif plan.name == 'v6':
        args = ['--inputs', job['input'], '--model', str(ver/'models'/job['model_name']),
                '--run', name, '--first', str(frames[0]), '--last', str(frames[-1])]
        if job['trial']:
            args.append('--trial')
    else:
        raise ValueError('非原生入口')
    if folder.exists():
        raise FileExistsError('拒绝复用记录 ' + str(folder))
    subprocess.run([sys.executable, '-Bu', str(BASE/plan.source), *args], check=True)
    if plan.name == 'v6':
        with (folder/'observations.jsonl').open(encoding='utf-8') as f:
            for line in f:
                yield from json.loads(line)['rows']
    else:
        records = json.loads((folder/'observations.json').read_text(encoding='utf-8'))
        if isinstance(records, dict):
            if records['metadata'].get('scan_reused'):
                raise ValueError('程序复用了扫描，不能计入独立结果')
            yield from records['observations']
        else:
            yield from records


def prepare_scan():
    """v2 每张图独立判断，无跨帧缓存。每个进程只加载本版检测器。"""
    cv2.setNumThreads(1)
    sys.path.insert(0, str(BASE/'v2'/'programs'))


def scan_image(pair):
    from marker_detector import detect_markers, identify_aircraft
    f, cam = pair
    gray = image(cam, f)
    found = identify_aircraft(detect_markers(gray), gray)
    x, y = found['right_point_top'] if found['ok'] else (None, None)
    return dict(frame=f, camera=cam, identified=found['ok'], reason=found['reason'], x_top=x, y_top=y)


def scan(frames, workers):
    """后台按图计算，输出仍按原时刻和相机顺序排列。"""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    pairs = ((f, cam) for f in frames for cam in AIR)
    count = min(workers, len(os.sched_getaffinity(0)), len(frames)*len(AIR))
    if count == 1:
        prepare_scan()
        yield from map(scan_image, pairs)
    else:
        with ProcessPoolExecutor(count, mp_context=get_context('spawn'), initializer=prepare_scan) as pool:
            yield from pool.map(scan_image, pairs)


def unpack(rows, frames, ids):
    seen = np.zeros((len(frames), len(AIR), len(ids)), dtype=bool)
    obs = np.full((*seen.shape, 2), np.nan)
    reason = np.empty(seen.shape, dtype=object)
    for r in rows:
        label = r.get('identity_id', r.get('identity')) if len(ids) > 1 else ids[0]
        key = frames.index(r['frame']), AIR.index(r['camera']), ids.index(label)
        if seen[key]:
            raise ValueError('原程序出现重复身份')
        seen[key] = True
        reason[key] = r['reason']
        if r['identified']:
            xy = np.array([r['x_top'], r['y_top']], dtype=float)
            if not np.isfinite(xy).all():
                raise ValueError('原程序输出无效坐标')
            obs[key] = xy
    if not np.all(seen):
        raise ValueError('缺少原始逐点状态')
    return obs, reason


def execute(out):
    cv2.setNumThreads(1)
    job = json.loads((out/'invocation.json').read_text(encoding='utf-8'))
    plan = PLANS[job['plan']['name']]
    frames = range(job['first'], job['last']+1)
    if job['current_cameras']:
        if plan.family not in ('mose','scan') or job['camera_source'] or job['landmarks']:
            raise ValueError('现场测量与原始场地标定不可混用')
        calib = calibration(job['current_cameras'], AIR)
    else:
        from field_calibration import current
        calib = current(BASE/'field_input', job['camera_source'], job['landmarks'], out)
    if any(size != (4096, 3000) for size in calib.size):
        raise ValueError('四机标定与原图分辨率不一致')
    stamps = clock(Path(job['input']), frames)
    if plan.family in ('scan', 'native'):
        rows = scan(frames, job['workers']) if plan.family == 'scan' else invoke(plan, job, frames)
        obs, reason = unpack(rows, frames, plan.identities)
        return export(out, calib, list(frames), stamps, plan.identities, obs, reason)
    if plan.family == 'mose':
        from queries import replay
        return replay(plan, job, out, frames, calib, stamps)
    raise ValueError('未实现本版本方法')


if __name__ == '__main__':
    result = execute(Path(sys.argv[1]))
    print(json.dumps(dict(finished=now(), statistics=result), ensure_ascii=False, allow_nan=False))
