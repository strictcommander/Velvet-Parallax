"""用开发段的原始未配对暗峰增加构型覆盖。机身方向只来自三维点云及已测光线。"""
import numpy as np
from black_data import holdout, blocks, archive, report
from black_chains import isolated
from black_volume import Scene
from rigid_bundle import transform, ensure_rotation
from calib_scene import centers


def observe(pool, solution, mask, stride):
    frames, ids, pose = (solution[k] for k in ('frames', 'ids', 'pose'))
    T, P, body = (solution[k] for k in ('T', 'P', 'body'))
    if (pool.mode != 'development' or holdout(frames).any()
            or not np.array_equal(frames, pool.frames) or stride < 1):
        raise ValueError('观测扩展只允许在开发段进行')
    pool.validate(frames, ids, solution['obs'])
    valid = np.isfinite(pose).all((1, 2))
    take = []
    for part in blocks(frames):
        for q in range(0, len(part), 32):
            times = np.searchsorted(frames, part[q:q+32])
            hit = times[valid[times]]
            if len(hit):
                take.extend(np.unique(np.r_[hit[::stride], hit[-1]]))
    idx = np.asarray(take, int)
    if not len(idx):
        raise ValueError('没有建图参考时刻')
    ensure_rotation(pose[idx, :, :3])
    remaining = np.zeros(len(mask), bool)
    for k in idx:
        for c in range(len(T)):
            rows = isolated(pool, pool.select(frames[k], cameras=(c,), mask=mask))
            linked = np.isin(pool.candidate_id[rows], ids[k, c])
            remaining[rows[~linked]] = True
    scene = Scene(T, P, pool, frames[idx], pose[idx], remaining)
    return scene, idx


def incidences(body, pose, T, obs):
    """最小主分量仅区分观察方向，正负号由实测数量加权选定，不等同机体真实轴。"""
    _, _, V = np.linalg.svd(body-body.mean(0), full_matrices=False)
    normal = pose[:, :, :3] @ V[-1]
    rays = centers(T)[None]-transform(pose, body.mean(0)[None])
    angle = (rays*normal[:, None, :]).sum(2)/np.linalg.norm(rays, axis=2)
    seen = np.isfinite(obs[..., 0]).sum(2)
    # 未解帧没有视线。零乘 NaN 仍为 NaN，正反号只由有观测部分决定。
    valid = seen > 0
    if not np.isfinite(angle[valid]).all():
        raise ArithmeticError('有效观测无视角方向')
    if (angle[valid]*seen[valid]).sum() < 0:
        angle *= -1
    return angle


def expand(pool, solution, folder, policy, stride=4):
    folder.mkdir(parents=True, exist_ok=False)
    scene, where = observe(pool, solution, pool.dark_corr > policy.correlation, stride)
    seed, pairs = scene.propose(range(len(where)), 3.)
    addition = scene.construct(seed, radius=4., min_views=10, min_frames=5, chunk=480)
    shape = solution['body']
    body = np.vstack([shape, addition['body']])
    angle = incidences(shape, scene.pose, scene.T, solution['obs'][where])
    seen = addition['ids'] >= 0
    opposite_support = (seen & (angle[:, :, None] < 0)).sum((0, 1))
    # 三个方向相反的实测只用来分组检索初值。所有新身份均保留在最终构型内。
    sparse = len(shape)+np.flatnonzero(opposite_support >= 3)
    archive(folder/'扩展候选.npz', **addition, source_rows=pairs, frames=scene.frames,
            sample=where, cosine=angle, opposite_support=opposite_support, sparse=sparse)
    report(folder/'扩展说明.json', dict(before=len(shape), after=len(body), seeds=len(seed),
           frames=scene.frames, step=stride, sparse=sparse, raw_rows=sum(map(len, scene.groups))))
    return body, sparse
