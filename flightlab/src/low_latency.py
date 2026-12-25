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
from tracks import CAMS, FRAMES, LAB, ROOT, files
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


def check_stream(path, y, poses):
    from body import angles
    from recording import ticks
    stamps, _ = ticks()
    with path.open() as rows:
        for i, (f, line) in enumerate(zip(FRAMES, rows, strict=True)):
            event = json.loads(line)
            if event['frame'] != f or event['stamps'] != stamps[i].tolist():
                raise ValueError('输出与相机帧号不匹配')
            xy = np.full((4,4,2), np.nan)
            for c, k, u, v in event['xy']:
                if np.isfinite(xy[c,k]).any():
                    raise ValueError('同一身份重复输出')
                xy[c,k] = [u,v]
            np.testing.assert_array_equal(xy, y[i])
            if np.isfinite(poses[i]).all():
                np.testing.assert_array_equal(poses[i,:,3], event['position_m'])
                np.testing.assert_array_equal(angles(poses[i]), event['angles_deg'])
            elif event['position_m'] is not None or event['angles_deg'] is not None:
                raise ValueError('空缺姿态与在线输出不一致')


def io_report():
    values = dict(x.split(': ') for x in Path('/proc/self/io').read_text().splitlines())
    return {k:int(values[k]) for k in ('read_bytes','rchar','syscr')}


def replay(calibration, processes=10, version='v8.8'):
    if version not in ('v8.8', 'v8.9'):
        raise ValueError('只支持 v8.8 和 v8.9')
    parallel_seeds = version == 'v8.9'
    from live import replay_ordered, infer, detect, torch, estimate, legacy, validation_frames
    from live import export, verify, verify_sources, score
    from recording import Session, save
    with Session(version,'原速逐帧回放',len(CAMS)*len(FRAMES)) as log:
        with log.stage('load'):
            with np.load(calibration) as params:
                P, T = params['P'], params['T']
            X = estimate(T,P,legacy(),validation_frames())
            model = infer(LAB/'work'/'v8_HeatmapCNN')
            detect(model, np.zeros((4,750,1024),np.uint8))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            save(log.out/'configuration.json', dict(version=log.version, model='v8_HeatmapCNN',
                 processes=processes, parallel_seeds=parallel_seeds, causal=True, cameras=CAMS, gate_px=14.,
                 calibration=str(Path(calibration).resolve().relative_to(ROOT)),
                 measurement='landmark_measure.fit', solver='analytic_pose', timestamp_hz=10**9))
            np.savez(log.out/'frozen.npz',body=X,T=T,P=P)
        start = io_report()
        with peak_pool(X,T,P,14.,processes,parallel_seeds) as send, log.stage('recognition'):
            y,A,S = replay_ordered(log,model,X,T,P,send,True)
        finish = io_report()
        save(log.out/'disk_io.json', {k:finish[k]-start[k] for k in finish})
        with log.stage('export'):
            export(log,y,A,S,X,T,P)
            log.update(export_complete=True)
        with log.stage('verification'):
            verify(log,y,A)
            verify_sources(log.out,y)
            check_stream(log.art/'在线输出.jsonl', y, A)
            save(log.out/'quality.json', score(y))
    return log.out


if __name__ == '__main__':
    replay(sys.argv[1], int(sys.argv[2]), *sys.argv[3:])
