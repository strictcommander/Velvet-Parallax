"""原图分段回放和版本内的样本核查。相机之间不传递当次观测或历史状态。"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from time import perf_counter
import cv2
import numpy as np
from black_data import CAMERAS, FRAMES, blocks, holdout
from black_replay import pack, run_section, diagnostics
from rigid_bundle import ensure_rotation
from verify_geometry import distribution


_STATE = None


def solve_one(task):
    group, reverse = task
    pool, scene, cams, policy, search, measured, engine = _STATE
    return engine(pool, group, cams, scene, policy, search, measured, backward=reverse)


def parallel(pool, scene, cameras, policy, *, workers=1, measured=None, backward=False,
             width=None, engine=run_section):
    """按独立连续时段并行。每个子任务都要从头识别，不允许跨越留时段边界传递状态。"""
    global _STATE
    if _STATE is not None:
        raise RuntimeError('不可嵌套分发')
    cams = tuple(cameras)
    if (not cams or len(cams) != len(set(cams)) or not set(cams).issubset(range(len(CAMERAS)))):
        raise ValueError('机位集合无效')
    if workers < 1 or (width is not None and width < 1):
        raise ValueError('并行参数无效')
    allowed = np.isin(pool.cam, cams)
    high = np.zeros(len(allowed), bool)
    high[allowed] = pool.dark_corr[allowed] > policy.correlation
    if measured is None:
        measured = high
    if (measured.shape != allowed.shape or measured.dtype.kind != 'b' or np.any(measured & ~allowed)):
        raise ValueError('测量超出许可机位')
    tasks = []
    for section in blocks(pool.frames):
        n = len(section) if width is None else width
        tasks.extend((section[i:i+n], backward) for i in range(0, len(section), n))
    start = perf_counter()
    cv2.setNumThreads(1)
    _STATE = (pool, scene, cams, policy, high, measured, engine)
    try:
        count = min(workers, len(tasks), len(os.sched_getaffinity(0)))
        if count == 1:
            solved = list(map(solve_one, tasks))
        else:
            with ProcessPoolExecutor(max_workers=count, mp_context=mp.get_context('fork')) as executor:
                solved = list(executor.map(solve_one, tasks))
    finally:
        _STATE = None
    result = pack([item for group in solved for item in group], scene, cams)
    result['wall_seconds'] = perf_counter()-start
    check(pool, result)
    return result


def check(pool, result):
    pool.validate(pool.frames, result['ids'], result['obs'])
    good = np.isfinite(result['pose']).all((1, 2))
    if (not np.isnan(result['pose'][~good]).all()
            or not np.array_equal(good, (result['ids'] >= 0).any((1, 2)))):
        raise ValueError('相机实测与姿态状态不匹配')
    ensure_rotation(result['pose'][good, :, :3])
    if not np.array_equal(result['frames'], pool.frames):
        raise ValueError('遗漏了原始时刻')
    valid = np.isin(np.arange(len(CAMERAS)), result['cameras'])
    if np.any(result['ids'][:, ~valid] >= 0):
        raise ValueError('发生机位越界指派')


def score(data):
    found = data['ids'] >= 0
    error = diagnostics(data)
    solved = np.isfinite(data['pose'][:, 0, 0])
    summary = {}
    for key, choose in [('all', np.ones(len(found), bool)), ('development', ~holdout(data['frames'])),
                        ('holdout', holdout(data['frames']))]:
        if not choose.any():
            continue
        status, count = np.unique(data['status'][choose], return_counts=True)
        n = found[choose].sum(1)
        summary[key] = dict(frames=int(choose.sum()), solved=int(solved[choose].sum()),
                            measurements=int(n.sum()), identities_per_time=int((n > 0).sum()),
                            stereo_or_more=int((n > 1).sum()), active_identities=int((n > 0).any(0).sum()),
                            single=int((n == 1).sum()), ambiguous=int(data['ambiguous'][choose].sum()),
                            status=dict(zip(status.tolist(), count.tolist())),
                            reprojection=distribution(error[choose][found[choose]], pixels=True))
    return summary


def overlap(reference, current):
    """严格按实测身份、机位、帧比较，另报命中同一原始峰与否。新增身份不能抵消原身份丢失。"""
    if not (np.array_equal(reference['frames'], current['frames'])
            and np.array_equal(reference['cameras'], current['cameras'])):
        raise ValueError('比较时段或机位不一致')
    # 扩展只能追加身份。不得重新排序原有编号。
    m = reference['ids'].shape[-1]
    if current['ids'].shape[-1] < m:
        raise ValueError('需保留原有全部身份列，缺测使用 -1')
    a = reference['ids']
    b = current['ids'][:, :, :m]
    n = int((a >= 0).sum())
    count = int((b >= 0).sum())
    common = (a >= 0) & (b >= 0)
    identical = common & (a == b)
    error = diagnostics(current)[:, :, :m]
    return dict(reference=n, current=count, best=max(n, count),
                ratio=count/max(n, count) if max(n, count) else None, common=common.sum(),
                retained=common.sum()/n if n else None, same_peak=identical.sum(),
                new_identity_observations=int((current['ids'][:, :, m:] >= 0).sum()),
                lost=int(((a >= 0) & (b < 0)).sum()), gained=int(((b >= 0) & (a < 0)).sum()),
                referenced_error=distribution(error[a >= 0], pixels=True))
