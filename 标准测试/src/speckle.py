"""多视角黑点射线深度搜索、双向最近邻对应与三维束调整。"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import partition, SIZE, write_csv
from model import Data, apply, bundle, evaluate
from dots import views_of, projection, rays


def load_points(path, s, times):
    raw = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    group = defaultdict(list)
    for k, (t, c) in enumerate(raw[:, :2].astype(int)):
        if partition(t) != "optics":
            raise ValueError("散点数据混入其他分组")
        group[t, c].append(k)
    out = []
    for view in views_of(s, times):
        j, c, t, r, a, l = view
        ids = np.array(group[t, c], dtype=int)
        if len(ids):
            out.append((view, ids, cKDTree(raw[ids, 3:5])))
    return raw, out


def select_anchor(views):
    # 主翼完全入镜、视线最接近机体坐标法向的一张标定图作为建点起始视图。
    corners = np.array([[x, y, .05] for x in [-.82,.82] for y in [-.10,.10]])
    choices = []
    for k, ((_, _, _, R, T, l), _, _) in enumerate(views):
        uv = projection(corners, R, T, l)
        C = -R.T @ T
        if np.all((uv>20) & (uv<np.array(SIZE)-20)):
            choices.append((C[2]/np.linalg.norm(C), k))
    return max(choices)[1]


def initial_cloud(views, raw, anchor):
    (j, c, t, R, T, l), idx, _ = views[anchor]
    C, direction = rays(raw[idx, 3:5], R, T, l)
    z = np.arange(-.09, .191, .0025)
    xyz = C + (direction/direction[:, 2:])[:, None, :] * (z[None,:,None]-C[2])
    x, y = xyz[..., 0], xyz[..., 1]
    region = ((abs(x)<.9) & (abs(y)<.14)) | ((abs(x)<.085) & (y>-.43) & (y<.48))
    keys = np.where(region)
    samples = xyz[keys]
    score = np.zeros(len(samples))
    for (_, _, _, r, a, lens), _, tree in views:
        xy = projection(samples, r, a, lens)
        dist = tree.query(xy, distance_upper_bound=7.)[0]
        score += np.exp(-.5*(dist/2.5)**2)
    votes = np.zeros(region.shape)
    votes[keys] = score
    best = votes.max(axis=1)
    # 单个目标在大角度变化的多机多帧中反复出现才可加入点云。
    good = best > len(views)*.06
    xyz = xyz[good, votes.argmax(axis=1)[good]]
    best = best[good]
    ref = idx[good]
    neighbors = cKDTree(xyz).query_ball_point(xyz, .009)
    keep = [i for i, near in enumerate(neighbors) if i == near[np.argmax(best[near])]]
    return xyz[keep], ref[keep], best[keep]


def associate(s, views, raw, gate):
    rows = []
    for (j, c, t, _, _, _), idx, tree in views:
        R = s.R[c] @ s.A[j]
        T = s.R[c] @ s.b[j]+s.t[c]
        pred = projection(s.X, R, T, s.lens[c])
        dist, local = tree.query(pred, distance_upper_bound=gate)
        i = np.flatnonzero(dist < gate)
        if len(i) == 0:
            continue
        k = idx[local[i]]
        rev = cKDTree(pred).query(raw[k, 3:5])[1]
        ok = rev == i
        rows.extend((c, j, p, q) for p, q in zip(i[ok], k[ok]))
    c,j,p,k = np.array(rows, dtype=int).T
    return Data(c, j, p, raw[k, 3:5]), k


def connected(d, npoints, ntimes, min_support=30, min_spots=12):
    # 少量视线无法支撑未知机体姿态；迭代取二部图的稳定子图。
    mask = np.ones(len(d.uv), dtype=bool)
    while True:
        npt = np.bincount(d.point[mask], minlength=npoints)
        nt = np.bincount(d.time[mask], minlength=ntimes)
        new = (npt[d.point]>=min_support) & (nt[d.time]>=min_spots) & mask
        if not new.any():
            raise ValueError("稳定散点不足")
        if np.array_equal(new, mask):
            return mask
        mask = new


def summary(s, d):
    error = np.linalg.norm(evaluate(s, d)[0], axis=1)
    print("散点", len(np.unique(d.point)), "帧", len(np.unique(d.time)), "观测", len(error),
          "分位", np.round(np.percentile(error,[25,50,75,90,95,99,100]), 3),
          "焦距", np.round(s.lens[:, 0], 2), flush=True)


def match(s, times, path, verbose=False):
    raw, views = load_points(path, s, times)
    anchor = select_anchor(views)
    X, ref, votes = initial_cloud(views, raw, anchor)
    s = s.copy()
    s.X = X
    audit = []
    for loop, gate in enumerate([7., 4.]):
        d, k = associate(s, views, raw, gate)
        keep = connected(d, len(s.X), len(s.b))
        for i, p, used in zip(k, d.point, keep):
            audit.append((loop, i, p, int(used)))
        d = d.select(keep)
        if verbose:
            summary(s, d)
        s, h = bundle(s, d, scale=[2., 1.][loop], steps=28, method="cauchy")
        if verbose:
            summary(s, d)
    return s, d, raw, ref, votes, audit


def audit_files(path, s, d, raw, ref, votes, audit):
    defs = (np.bincount(d.point, minlength=len(s.X)))
    write_csv(path/"landmarks.csv", ["feature","seed_frame","seed_camera","seed_idx","support","count",
              "x_body","y_body","z_body"], ([p, *raw[k,:3].astype(int), score, count, *xyz]
              for p, (k,score,count,xyz) in enumerate(zip(ref,votes,defs,s.X))))
    write_csv(path/"links.csv", ["iteration","raw_row_zero_based","feature","included"], audit)
