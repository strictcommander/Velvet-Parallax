"""复用登记的原算法，从四路原图重新提点、关联和求解。每次重算机体标定与相邻帧运动范围。"""
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from contextlib import ExitStack
from collections import deque
from multiprocessing import get_context
from time import perf_counter
from types import SimpleNamespace
import subprocess
import json
import os
import numpy as np
import cv2
from tracks import AIR, BASE, ROOT, FOUR, SCRATCH, HEAT
from pipeline import image
from reconstruction import export, now, save, table
from queries import reference
from tracks import FIRST, FRAMES, files, validation_frames
from body import estimate, angles

from temporal import assign_paths, solve_observations
from associate import observation

from heat import infer
from replay import detect

GATE = 14.
def scalar_points(pair):
    f, c = pair
    cv2.setNumThreads(1)
    return (f, c, reference(image(AIR[c], f)))

def initialize(out, frames, T, P, workers):
    start = perf_counter()
    held = validation_frames()[np.asarray(frames) - FIRST]
    obs = np.full((len(frames), 4, 4, 2), np.nan)
    candidates = ((f, c) for i, f in enumerate(frames) if not held[i] for c in range(4))
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        for f, c, points in pool.map(scalar_points, candidates):
            if points is not None:
                obs[frames.index(f), c] = points
    with (out / 'initialization.npz').open('xb') as fp:
        np.savez(fp, frames=list(frames), excluded=held, initial=obs)
    X = estimate(T, P, obs, held)
    diff = np.linalg.norm(np.diff(obs, axis=0), axis=-1)
    if not np.isfinite(diff).any() or not np.isfinite(X).all():
        raise ValueError('本次原图不能独立建立刚体或相邻帧运动范围')
    limit = float(np.nanmax(diff))
    save(out / 'initialization.json', dict(seconds=perf_counter() - start, motion_px=limit, body=X.tolist(), observations=int(np.isfinite(obs[..., 0]).sum()), source='本次原图四圆几何，无历史坐标，沿用历史算法的运动范围定义', note='先完成本段非留出帧预标定，再启动回放。预标定时间另计，不能宣称从零开始的实时相机。'))
    return (X, limit)

def prepare_reader(version):
    target = SCRATCH / 'area.so'
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(['g++', '-std=c++17', '-O3', '-mavx2', '-fPIC', '-shared', str(ROOT / 'programs' / 'area.cpp'), '-o', str(target)], check=True)
    from quarter import file_disk
    return file_disk

def measure_group(version, model, frames, reader, pool):
    data = list(pool.map(reader, frames))
    gray, small = (None, [row[0] for row in data])
    peaks = detect(model, small)[0]
    return (gray, peaks)

def split_frame(frame, peaks, shared, pool, analytic):
    from worker import compute
    solver = None
    jobs = [pool.submit(compute, (frame, dict(kind='measure', i=c, peaks=p)), *shared, solver) for c, p in enumerate(peaks)]
    fine = []
    for i, job in enumerate(jobs):
        f, c, row, *_ = job.result()
        if (f, c) != (frame, i):
            raise ValueError('相机或帧顺序错误')
        fine.append(row)
    f, values, answer, *_ = compute((frame, dict(kind='assign', points=fine)), *shared, solver)
    if f != frame or values != fine:
        raise ValueError('相机分发中测量值有变化')
    return (fine, answer)

def dense_center(task):
    import experimental_gradient as gradient
    frame, c, m, edge = task
    patch, origin = gradient.window(AIR[c], frame, *edge[1:3])
    xy, quality = gradient.fit(patch, edge[1:3] - origin, edge[3:5], edge[5])
    return (frame, c, m, xy + origin, quality)

def recenter(version, frame, ps, obs, pose, sens, shared, pool, overlap):
    X, T, P, gate = shared
    tasks = []
    for c, m in np.argwhere(np.isfinite(obs[..., 0])):
        edge, = ps[c][np.all(ps[c][:, 1:3] == obs[c, m], axis=1)]
        tasks.append((frame, int(c), int(m), edge))
    fn = dense_center
    values = pool.map(fn, tasks)
    result = np.full_like(obs, np.nan)
    for task, value in zip(tasks, values, strict=True):
        f, c, m, point = value[:4]
        if (f, c, m) != task[:3] or not np.isfinite(point).all():
            raise ValueError('对称测量缺失或顺序错误')
        result[c, m] = point
    if not np.array_equal(np.isfinite(result), np.isfinite(obs)):
        raise ValueError('对称测量改变观测身份')
    if np.isfinite(pose).all():
        fit = solve_observations(X, result, T, P, pose, gate)
        if fit is None:
            raise ArithmeticError(f'第 {frame} 帧重算姿态不满足几何条件')
        pose, sens = fit
    return (result, pose, sens)

def track(plan, job, out, frames, X, T, P, limit):
    n, version, workers = (len(frames), plan.name, job['workers'])
    shared = (X, T, P, GATE)
    model = infer((BASE / HEAT).parent)
    reader = prepare_reader(version)
    history = None
    ellipse = None
    obs = np.full((n, 4, 4, 2), np.nan)
    poses = np.full((n, 3, 4), np.nan)
    sens = np.full((n, 6), np.nan)
    points, pending = ([], deque())
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(workers))
        log = stack.enter_context((out / 'measurements.jsonl').open('x', encoding='utf8'))
        overlap, dispatch, processes = (None, None, None)
        processes = stack.enter_context(ProcessPoolExecutor(workers, mp_context=get_context('spawn')))

        def accept(f, start, fine, answer):
            i = frames.index(f)
            if i != len(points):
                raise ValueError('相机组乱序或跳帧')
            ps = [np.asarray(row, float).reshape(-1, 8) for row in fine]
            points.append(ps)
            if answer is not None:
                match, poses[i], sens[i] = answer
                obs[i] = observation(match, ps)
            log.write(json.dumps(dict(frame=int(f), start=start, end=now(), candidates=[row.tolist() for row in ps], measured=int(np.isfinite(obs[i, ..., 0]).sum())), ensure_ascii=False, allow_nan=False) + '\n')
            log.flush()
        for frame in frames:
            start = now()
            gray, peaks = measure_group(version, model, [files(cam, frame) for cam in AIR], reader, pool)
            fine, answer = split_frame(frame, peaks, shared, processes, version in {'v8.6', 'v8.7'})
            accept(frame, start, fine, answer)
        if len(points) != n:
            raise ValueError('观测总帧数错误')
        linked, events = assign_paths(points, obs, limit)
        changed = np.flatnonzero((np.isfinite(linked) != np.isfinite(obs)).any((1, 2, 3)))
        for i in changed:
            solved = solve_observations(X, linked[i], T, P, poses[i], GATE)
            if solved is None:
                poses[i], sens[i] = (np.nan, np.nan)
            else:
                poses[i], sens[i] = solved
        obs = linked
        save(out / 'paths.json', dict(events=events, changed=len(changed)))
        with (out / 'before_optics.npz').open('xb') as fp:
            np.savez(fp, frames=list(frames), obs=obs, poses=poses)
        for i, frame in enumerate(frames):
            obs[i], poses[i], sens[i] = recenter(version, frame, points[i], obs[i], poses[i], sens[i], shared, pool, None)
    return (obs, poses, sens)

def replay(plan, job, out, frames, calib, stamps):
    T, P = calib.compact()
    if plan.family == 'outline' and (not np.array_equal(FRAMES, list(frames))):
        raise ValueError('本版原始机身轮廓标定和双向求解要求完整 736 组')
    X, limit = initialize(out, frames, T, P, job['workers'])
    if os.environ.get('BLACK_GPU_PHASED') == '1':
        # 原图预标定已完成，尚未进入网络加载。只接受本次输出目录内的新授权。
        import stat
        from time import sleep
        grant = out / 'gpu.granted'
        if os.path.lexists(grant):
            raise FileExistsError('显卡申请前已有授权文件')
        requested, start = now(), perf_counter()
        save(out / 'gpu.request', dict(version=plan.name, requested=requested))
        while True:
            try:
                token = grant.lstat()
            except FileNotFoundError:
                sleep(0.25)
                continue
            if not stat.S_ISREG(token.st_mode) or token.st_uid != os.geteuid() or token.st_nlink != 1:
                raise ValueError('显卡授权须为本次任务的独立普通文件')
            break
        save(out / 'gpu_wait.json', dict(version=plan.name, requested=requested,
             granted=now(), seconds=perf_counter() - start))
    obs, poses, sensitivity = track(plan, job, out, frames, X, T, P, limit)
    stats = export(out, calib, list(frames), stamps, FOUR, obs)
    front = np.isfinite(poses[:, 0, 0])
    edges = np.zeros(len(frames), bool)
    current = out / 'marker_poses.npz'
    with current.open('xb') as fp:
        np.savez(fp, frames=list(frames), T=T, P=P, obs=obs, body=X, poses=poses, sensitivity=sensitivity)
    rows = []
    for i, f in enumerate(frames):
        if not (front[i] or edges[i]):
            rows.append([f, '未解', *[''] * 6])
            continue
        rows.append([f, '标记点' if front[i] else '轮廓', *poses[i, :, 3], *angles(poses[i])])
    table(out / '飞机姿态.csv', ['帧号', '来源', 'X_m', 'Y_m', 'Z_m', '横滚角_deg', '俯仰角_deg', '偏航角_deg'], rows)
    with (out / 'poses.npz').open('xb') as fp:
        np.savez(fp, frames=list(frames), poses=poses, marker_pose=front, outline=edges)
    stats.update(marker_pose=int(front.sum()), outline_only=int(edges.sum()), missing_pose=int((~front & ~edges).sum()))
    save(out / 'summary.json', stats)
    return stats
