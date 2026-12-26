"""对已定位暗峰建立短时身份链，并记录同期监督量。不生成新位置。"""
from time import perf_counter
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree
from black_link import affine_seed, neighbor_scale, symmetric, view
from black_data import holdout
from spot_pairs import stereo, cliques, linear_points
from calib_match import sampson


def isolated(pool, indices):
    """为建图初值识别无法分辨的重叠峰。原始表及后续测量不删项。"""
    if not len(indices):
        return indices
    q = pool.xy[indices]
    tree = cKDTree(q)
    r = pool.minor[indices]/2
    dist, neighbor = tree.query(q, k=2)
    return indices[dist[:, 1] >= r]


def temporal(a, b):
    """仅对双向误差小于两侧相邻间距一半的唯一对应生成初始身份。"""
    if min(len(a), len(b)) < 4:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    da = cKDTree(a).query(a, k=2)[0][:, 1]
    db = cKDTree(b).query(b, k=2)[0][:, 1]
    spacing = np.sqrt(np.median(da)*np.median(db))
    if spacing == 0:
        raise ValueError('观测存在相同中心')
    H = affine_seed(a, b, spacing/5)
    ia, ib, value = symmetric(a, b, H, spacing/3)
    unique = value < .5*np.minimum(da[ia], db[ib])
    return ia[unique], ib[unique], value[unique]


def chains(pool, frames, P, mask, cameras):
    """标号从每个连续段第一帧重新开始，原图候选行号保持不变。"""
    frames = np.asarray(frames)
    if not len(frames) or np.any(np.diff(frames) != 1) or np.any(np.diff(holdout(frames))):
        raise ValueError('身份链不能越过断帧或留出边界')
    chain = []
    origin = []
    last_number = 0
    residuals = []
    count = []
    for cam in cameras:
        last_xy, last_index = None, None
        for t, f in enumerate(frames):
            rows = isolated(pool, pool.select(f, cameras=(cam,), mask=mask))
            x = view(pool.xy[rows], P[cam]) if len(rows) else np.empty((0, 2))
            ids = np.full(len(x), -1, int)
            if last_xy is not None:
                i, j, residual = temporal(last_xy, x)
                ids[j] = last_index[i]
                residuals.extend(residual)
            new = ids < 0
            ids[new] = np.arange(last_number, last_number+new.sum())
            last_number += new.sum()
            chain.append((t, ids, rows))
            count.append((int(f), cam, len(x), int((~new).sum())))
            origin.extend([cam]*int(new.sum()))
            last_xy, last_index = x, ids
    table = np.full((len(frames), last_number), -1, int)
    for t, ids, rows in chain:
        table[t, ids] = rows
    return table, np.array(origin, dtype=int), np.array(count, int), np.asarray(residuals)


def pair_samples(pool, track, cameras, T, P, ref, tolerance):
    """同一时刻正深度极线配对，再计算其短时链的全部共同观测残差。"""
    selected = np.flatnonzero(track[ref] >= 0)
    rows = track[ref, selected]
    edges, xyz, errors = stereo(pool.xy[rows], cameras[selected], T, P, tolerance)
    source = selected[edges]
    count = len(edges)
    history = np.full((len(track), count), np.nan)
    pos = track[:, source]
    together = (pos >= 0).all(2)
    for a, b in combinations(range(len(T)), 2):
        use = (cameras[source[:, 0]] == a) & (cameras[source[:, 1]] == b)
        t, e = np.where(together & use[None])
        if len(e):
            i, j = pos[t, e].T
            history[t, e] = sampson(T, P, a, b, pool.xy[i], pool.xy[j])
    if not np.array_equal(together, np.isfinite(history)):
        raise ValueError('同步身份的极线残差不完整')
    return source, xyz, history


def anchor(pool, frames, T, P, mask, ref, tolerance, cameras=None):
    if cameras is None:
        cameras = tuple(range(len(T)))
    track, cam, ct, err = chains(pool, frames, P, mask, cameras)
    pairs, xyz, history = pair_samples(pool, track, cam, T, P, ref, tolerance)
    return dict(frames=np.asarray(frames), ref=ref, track=track, cam=cam, counts=ct, err=err,
                pairs=pairs, xyz=xyz, history=history, T=T, P=P)
