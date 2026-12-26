"""从同刻多机和相邻帧的黑点射线生成刚体建图初值。候选不等于物理身份。"""
import numpy as np
from point_rank import point_rank
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from spot_pairs import cliques
from rigid_bundle import RigidBundle, align, transform
from verify_geometry import triangulate, project, distribution


def groups(edge, cameras, support):
    """联通且无同机冲突的成组观测。若同一相机对应多个候选，作为歧义单列。"""
    if support >= 3:
        t, _ = cliques(edge, cameras)
        a = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]])
    else:
        a = edge
    n = len(cameras)
    graph = coo_matrix((np.ones(len(a), np.int8), a.T), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    count = np.bincount(labels)
    indices = np.argsort(labels)
    start = count.cumsum()-count
    accepted = []
    conflict = []
    for v in np.flatnonzero(count >= support):
        ids = indices[start[v]:start[v]+count[v]]
        if len(np.unique(cameras[ids])) == len(ids):
            accepted.append(ids)
        else:
            conflict.append(ids)
    return accepted, conflict


def windows(seeds, pool, min_common, sigma, absolute, support):
    """用连续共同观测比较极线偏差及其随时间的变化，保留全体检验信息。"""
    d = seeds['history']
    n = np.isfinite(d).sum(0)
    bias = np.nanmedian(d, 0)
    noise = np.nanstd(d, 0)
    ok = (n >= min_common) & (noise <= sigma) & (np.abs(bias) <= absolute)
    cam = seeds['cam']
    accepted, conflict = groups(seeds['pairs'][ok], cam, support)
    tr = seeds['track']
    nc = len(seeds['T'])
    ids = np.full((len(tr), nc, len(accepted)), -1, int)
    for k, group in enumerate(accepted):
        ids[:, cam[group], k] = tr[:, group]
    valid = ids >= 0
    obs = np.full(ids.shape+(2,), np.nan)
    obs[valid] = pool.xy[ids[valid]]
    ids[valid] = pool.candidate_id[ids[valid]]
    if not np.array_equal(seeds['frames'], pool.frames):
        if not np.isin(seeds['frames'], pool.frames).all():
            raise ValueError('时间段不属于此次任务')
    else:
        pool.validate(seeds['frames'], ids, obs)
    return dict(frames=seeds['frames'], ids=ids, obs=obs, count=n, bias=bias, noise=noise,
                eligible=ok, ref=int(seeds['ref']), conflicts=len(conflict),
                conflict_tracks=sum(map(len, conflict)))


def direct_start(data, T, P):
    """参考帧的直接交会确定初始构型，所有姿态由同一物理身份直接配准。"""
    obs, ref = data['obs'], data['ref']
    direct = triangulate(obs.swapaxes(1, 2), T, P)
    X = direct['xyz']
    if X.shape[1] < 3 or not np.isfinite(X[ref]).all():
        raise ValueError('参考帧未提供完整非退化结构')
    centre = X[ref].mean(0)
    body = X[ref]-centre
    poses = np.full((len(X), 3, 4), np.nan)
    for t, x in enumerate(X):
        seen = np.isfinite(x[:, 0])
        if seen.sum() < 3 or point_rank(body[seen]) < 2:
            continue
        poses[t] = align(body[seen], x[seen])
    return body, poses, direct


def joint_start(data, T, P, scale, max_iter=50):
    body, poses, direct = direct_start(data, T, P)
    solve = np.isfinite(poses[:, 0, 0])
    frame = np.flatnonzero(solve)
    ref = np.flatnonzero(frame == data['ref'])
    if len(ref) != 1:
        raise ValueError('参考帧刚体未定')
    obs = data['obs'][frame]
    geometry = RigidBundle(T, P, obs, scale=scale)
    shape, pose, info = geometry.solve(body, poses[frame], fixed=int(ref[0]), max_iter=max_iter)
    poses[frame] = pose
    pred = project(transform(poses, shape), T, P)[0].swapaxes(1, 2)
    err = np.linalg.norm(pred-data['obs'], axis=-1)
    mask = data['ids'] >= 0
    stats = dict(observations=mask.sum(), objects=shape.shape[0], usable=solve.sum(),
                 status=info['status'], iterations=len(info['cost'])-1,
                 reprojection=distribution(err[mask], pixels=True),
                 per_camera=[distribution(e[m], pixels=True) for e, m in
                             zip(err.swapaxes(0, 1), mask.swapaxes(0, 1))])
    return dict(frames=data['frames'], T=T, P=P, pose=poses, body=shape, obs=data['obs'],
                associations=data['ids'], error=err, direct=direct['xyz'], support=mask.sum(1)), stats
