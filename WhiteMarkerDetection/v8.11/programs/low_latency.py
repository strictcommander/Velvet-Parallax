"""v8.8 与 v8.9。先合并热图平台，再按独立的原图窗口并发量测。各结果按相机和原始峰序返回。"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from time import perf_counter
from pathlib import Path
import os
import sys
import json
import cv2
import numpy as np
from tracks import CAMS, FRAMES, ROOT, ROOT, files
from landmark_measure import maxima, fit
from differential import analytic_pose
from fast_assign import single, assign
from recording import now
from itertools import combinations


def prepare(sensor, barrier):
    global camera, ready
    cv2.setNumThreads(1)
    camera, ready = sensor, barrier


def warmup(_):
    # 等待所有进程完成导入和初始化，不读取任何时刻的图像。
    ready.wait(timeout=30)
    return os.getpid()


def find_peak(frame, c, peak):
    start = perf_counter()
    x, y, prob = peak
    raw = np.memmap(files(CAMS[c], frame), dtype=np.uint8, mode='r',
                    offset=1078, shape=(3000,4096))[::-1]
    result = fit(raw, np.array([x, y]), packed=True)
    point = None if result is None else [prob, *result]
    return frame, c, point, start, perf_counter()


def proposals(block):
    X, T, P, _ = camera
    candidates = []
    for c, points in block:
        # 每块按相机、组合、凸包循环次序展开，保持原算法的解序。
        candidates.extend(single([np.asarray(points, dtype=float)], X, T[c:c+1], P[c:c+1]))
    return candidates


def seed_jobs(pool, n, fine):
    # 四点组合互相独立。按原组合次序拆开，最后由同一进程统一检查所有候选。
    groups = [(c, points) for c, rows in enumerate(fine) for points in combinations(rows, 4)]
    if len(groups) < 2:
        return None
    count = (len(groups) + n - 1) // n
    chunks = [groups[i:i+count] for i in range(0,len(groups),count)]
    return [candidate for block in pool.map(proposals, chunks) for candidate in block]


def identify(frame, fine, seeds):
    start = perf_counter()
    views = [np.asarray(q, dtype=float).reshape(-1,8) for q in fine]
    answer = None
    if sum(map(len, views)) >= 4:
        result = assign(views, *camera, analytic_pose, single_seeds=seeds)
        if result is not None:
            ids, pose, _, sensitivity = result
            answer = [ids, pose.tolist(), sensitivity.tolist()]
    return frame, fine, answer, start, perf_counter(), now()


@contextmanager
def peak_pool(X, T, P, gate, n, parallel_seeds=False, *, with_pool=False, on_edge=None):
    if n < 1:
        raise ValueError('测量进程数必须为正')
    ctx = get_context('spawn')
    sync = ctx.Barrier(n)
    with ProcessPoolExecutor(n, mp_context=ctx, initializer=prepare,
                             initargs=((X, T, P, gate), sync)) as pool:
        if len(set(pool.map(warmup, range(n)))) != n:
            raise RuntimeError('测量进程未全部启动')

        def dispatch(frame, coarse):
            if len(coarse) != len(CAMS):
                raise ValueError('每一组必须有四台相机')
            # 每台相机的等高连通区域先在完整热图上求出，绝不拆分同一平台。
            groups = [(c, peak) for c, points in enumerate(coarse)
                      for peak in maxima(points)]
            fine = [[] for _ in CAMS]
            jobs = [(c, pool.submit(find_peak, frame, c, peak)) for c, peak in groups]
            first, last = [], []
            for c, job in jobs:
                f, index, point, start, end = job.result()
                if (f, index) != (frame, c):
                    raise ValueError('量测与帧号或相机不符')
                first.append(start)
                last.append(end)
                if point is not None:
                    if on_edge is not None:
                        on_edge(frame,c,len(fine[c]),point)
                    fine[c].append(point)
            seeds = seed_jobs(pool, n, fine) if parallel_seeds else None
            f, check, answer, begin, end, stamp = pool.submit(identify, frame, fine, seeds).result()
            if f != frame or check != fine:
                raise ValueError('求解时观测顺序发生变化')
            return frame, fine, answer, min(first, default=begin), max(last, default=begin), end, stamp

        yield (dispatch,pool) if with_pool else dispatch
