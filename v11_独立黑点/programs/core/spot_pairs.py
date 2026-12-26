"""暗斑与相机射线的几何关系。仅产生候选，不将邻近点直接认成同一身份。"""
from itertools import combinations
import numpy as np
from calib_optics import distortion, project
from calib_scene import points


def bundle_rays(uv, cameras, T, P):
    cam = np.asarray(cameras, int)
    uv = np.asarray(uv, float)
    if uv.shape != (len(cam), 2) or np.any((cam < 0) | (cam >= len(T))) or not np.isfinite(uv).all():
        raise ValueError('射线输入无效')
    q = np.ones((len(cam), 3))
    # 由反投影的局部雅可比把像素测量噪声传给极线约束。
    mats = np.empty((len(cam), 3, 2))
    for k in range(len(T)):
        use = cam == k
        if use.any():
            q[use, :2] = points(uv[use], P[k])
            D = distortion(q[use], P[k], True)[1][..., :2]
            mats[use] = T[k, :2, :3].T @ np.linalg.inv(D)
    ray = np.einsum('ni,nij->nj', q, T[cam, :, :3])
    return ray, mats


def pair_edges(i, j, xyz, deriv, centers, tolerance, *, limit=256):
    """返回满足正深度、双视图 Sampson 距离的射线对和最短公垂线中点。"""
    if tolerance <= 0 or limit < 1:
        raise ValueError('需要正的极线偏差范围及分块大小')
    src, dest = i, j
    if len(i[0]) == 0 or len(j[0]) == 0:
        return np.empty((0, 2), int), np.empty((0, 3)), np.empty(0)
    left, a = src
    right, b = dest
    baseline = centers[b]-centers[a]
    if np.linalg.norm(baseline) == 0:
        raise ValueError('两个光心重合')
    d = xyz[right]
    e = np.cross(baseline, d)
    pairs, pos, dist = [], [], []
    for first in range(0, len(left), limit):
        idx = left[first:first+limit]
        u = xyz[idx]
        f = np.cross(u, baseline)
        r = u @ e.T
        # 直接传播左右图像两个坐标分量的误差，量纲为像素。
        g = sum((deriv[idx, :, k] @ e.T)**2 + (f @ deriv[right, :, k].T)**2 for k in range(2))
        l, h = np.where((r*r <= tolerance*tolerance*g) & (g > 0))
        p, q = u[l], d[h]
        aa = (p*p).sum(1)
        ab = (p*q).sum(1)
        bb = (q*q).sum(1)
        det = aa*bb-ab**2
        pa, pb = p @ baseline, q @ baseline
        s = bb*pa-ab*pb
        t = ab*pa-aa*pb
        ok = (det > np.finfo(float).eps*aa*bb) & (s > 0) & (t > 0)
        point = (centers[a]+centers[b]+(s[ok, None]*p[ok]+t[ok, None]*q[ok])/det[ok, None])/2
        pairs.append(np.column_stack((idx[l[ok]], right[h[ok]])))
        dist.append(np.abs(r[l[ok], h[ok]])/np.sqrt(g[l[ok], h[ok]]))
        pos.append(point)
    return np.concatenate(pairs), np.concatenate(pos), np.concatenate(dist)


def stereo(uv, cam, T, P, tolerance):
    """从同一时刻的所有相机建立可能的两两对应，保留歧义。"""
    q, m = bundle_rays(uv, cam, T, P)
    centers = -np.einsum('nji,nj->ni', T[:, :, :3], T[:, :, 3])
    indices = [(np.flatnonzero(cam == c), c) for c in range(len(T))]
    result = [pair_edges(i, j, q, m, centers, tolerance) for i, j in combinations(indices, 2)]
    return tuple(np.concatenate(field) for field in zip(*result))


def cliques(edges, cams):
    """按多机互检列出完整三角和四边形。三角即使能扩成四边形仍保留。"""
    nb = {}
    for a, b in edges:
        if cams[a] >= cams[b]:
            raise ValueError('极线边须按相机编号递增')
        nb.setdefault(a, set()).add(b)
    empty = set()
    triples = []
    quads = []
    for a, b in edges:
        common = nb[a] & nb.get(b, empty)
        for c in sorted(common):
            triples.append((a, b, c))
            for d in sorted(common & nb.get(c, empty)):
                quads.append((a, b, c, d))
    return np.asarray(triples, int).reshape(-1, 3), np.asarray(quads, int).reshape(-1, 4)


def linear_points(indices, uv, cam, T, P):
    """多射线正交残差最小化。不能三角化的组合保留 NaN。"""
    q = bundle_rays(uv, cam, T, P)[0]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    ctr = -np.einsum('nji,nj->ni', T[:, :, :3], T[:, :, 3])
    H = np.eye(3)-q[:, :, None]*q[:, None, :]
    rhs = (H @ ctr[cam, :, None])
    A = H[indices].sum(1)
    b = rhs[indices].sum(1)
    valid = np.linalg.matrix_rank(A) == 3
    X = np.full((len(indices), 3), np.nan)
    X[valid] = np.linalg.solve(A[valid], b[valid])[..., 0]
    pred, depth = project(X, T, P)
    n = np.arange(len(indices))[:, None]
    c = cam[indices]
    e = np.linalg.norm(pred[n, c]-uv[indices], axis=-1)
    good = valid & (depth[n, c] > 0).all(1)
    X[~good] = np.nan
    e[~good] = np.nan
    return X, e


def common_landmarks(x, y, gate):
    """由黑点对距离建立刚体不变量相容图，行列分别代表源点对和目标点对。"""
    if gate <= 0:
        raise ValueError('距离不确定度应为正')
    ai = np.column_stack(np.triu_indices(len(x), 1))
    bi = np.column_stack(np.triu_indices(len(y), 1))
    da = np.linalg.norm(x[ai[:, 0]]-x[ai[:, 1]], axis=1)
    db = np.linalg.norm(y[bi[:, 0]]-y[bi[:, 1]], axis=1)
    idx = np.argsort(db)
    lo, hi = (np.searchsorted(db[idx], da+t*gate, side=s) for t, s in [(-1, 'left'), (1, 'right')])
    steps = hi-lo
    a = np.repeat(np.arange(len(ai)), steps)
    start = np.cumsum(steps) - steps
    b = idx[lo[a] + np.arange(len(a)) - start[a]]
    return ai[a], bi[b], da[a]-db[b]
