"""用黑贴片边线交点作非量尺特征，联合求解未知贴片形状、每帧姿态和相机参数。"""

from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from common import partition, write_csv
from model import State, Data, apply, default_lens, bundle, evaluate
from photometry import axes

# 只用于定义角点顺序和迭代初值。各点三维坐标全部放开，不约束共面、矩形或边长。
LAYOUT = np.array([[-.5, 0.], [.5, 0.], [-.2, .55], [.2, .55]])
RECT = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
INIT = np.column_stack(((LAYOUT[:, None]+.044*RECT).reshape(-1, 2), np.zeros(16)))


def order(frame, i):
    # 圆的两根半轴给出局部仿射归一化；用相邻贴片确定角点相位。
    row = frame[i]
    visible = np.isfinite(frame[:, 3])
    if visible.sum() < 2 or not np.isfinite(row[21]):
        return None
    T = np.linalg.inv(axes(row[3:8])).T
    known = LAYOUT[visible]-LAYOUT[i]
    local = (frame[visible, 3:5]-row[3:5]) @ T
    U, _, V = np.linalg.svd(known.T @ local)
    sign = np.linalg.det(U @ V)
    O = U @ np.diag([1., -sign]) @ V
    q = row[13:21].reshape(4, 2)
    pos = (q-q.mean(axis=0)) @ T @ O.T
    pos /= np.linalg.norm(pos, axis=1, keepdims=True)
    dots = (RECT @ pos.T)/np.sqrt(2)
    best = dots.argmax(axis=1)
    if len(set(best)) != 4 or dots.max(axis=1).min() < .75:
        return None
    return q[best]


def corners(obs):
    nframes, nc = obs.shape[:2]
    q = np.full((nframes, nc, 4, 4, 2), np.nan)
    for t in range(nframes):
        if partition(t) != "optics":
            continue
        for c in range(nc):
            for p, r in enumerate(obs[t, c]):
                if not (6 <= r[21] <= 22 and r[22] <= 1.25 and r[5]/r[6] > .16):
                    continue
                v = order(obs[t, c], p)
                if v is not None:
                    q[t, c, p] = v
    return q.reshape(nframes, nc, -1, 2)


def intrinsic(l):
    f, x, y = l[:3]
    return np.array([[f, 0., x], [0., f, y], [0., 0., 1.]])


def planar(q):
    lens = default_lens(q.shape[1])
    views = np.argwhere(np.isfinite(q[..., 0]).sum(axis=2) >= 12)
    rotations, offsets = [], []
    for t, c in views:
        keep = np.isfinite(q[t, c, :, 0])
        ok, rv, tv = cv.solvePnP(INIT[keep], q[t, c, keep], intrinsic(lens[c]), None,
                                  flags=cv.SOLVEPNP_IPPE)
        if not ok:
            raise RuntimeError(f"初始平面位姿失败 {c} {t}")
        rotations.append(cv.Rodrigues(rv)[0])
        offsets.append(tv[:, 0])
    nc = len(lens)
    images = q[views[:, 0], views[:, 1]]
    j, p = np.where(np.isfinite(images[:, :, 0]))
    d = Data(views[j, 1], j, p, images[j, p])
    s = State(lens, np.tile(np.eye(3), (nc, 1, 1)), np.zeros((nc, 3)), np.array(rotations),
              np.array(offsets), INIT.copy())
    return s, d, views


def init_rig(s, q, views):
    table = {tuple(key): j for j, key in enumerate(views)}
    for c in range(1, len(s.R)):
        ids = np.array([[j, table[t, c]] for (t, ci), j in table.items() if ci == 0 and (t, c) in table])
        if len(ids) < 3:
            raise ValueError(f"机位 0 和 {c} 之间共同标定姿态不足")
        a, b = ids.T
        R = s.A[b] @ s.A[a].transpose(0, 2, 1)
        s.R[c] = Rotation.from_matrix(R).mean().as_matrix()
        s.t[c] = np.median(s.b[b] - apply(s.R[c], s.b[a]), axis=0)
    times = np.unique(views[:, 0])
    A, B = [], []
    for t in times:
        js = np.flatnonzero(views[:, 0]==t)
        cs = views[js, 1]
        inv = s.R[cs].transpose(0, 2, 1)
        A.append(Rotation.from_matrix(inv @ s.A[js]).mean().as_matrix())
        B.append(np.median(apply(inv, s.b[js]-s.t[cs]), axis=0))
    s.A, s.b = np.array(A), np.array(B)
    j, c, p = np.where(np.isfinite(q[times, :, :, 0]))
    d = Data(c, j, p, q[times[j], c, p])
    return s, d, times


def stats(s, d):
    r = np.linalg.norm(evaluate(s, d)[0], axis=1)
    print("误差分位", np.round(np.percentile(r, [25,50,75,90,95,99,100]),3), "样本", len(r))
    print(np.round(s.lens,5), flush=True)


def adjust(s, d, schedule, rig, verbose=False):
    history = []
    for active, scale, loss, steps in schedule:
        s, costs = bundle(s, d, active=active, rig=rig, scale=scale, method=loss, steps=steps)
        history.append(costs)
        if verbose:
            print("步数", len(costs))
            stats(s, d)
    return s, history


def calibrate(obs, verbose=False):
    q = corners(obs)
    s, d, views = planar(q)
    if verbose:
        print("初始化", np.bincount(views[:,1]))
        stats(s, d)
    s, h1 = adjust(s, d, [((0,), 15, 'soft', 50), ((0,3,4), 4, 'soft', 55),
                           ((0,3,4), 2, 'cauchy', 45)], False, verbose)
    s, d, times = init_rig(s, q, views)
    if verbose:
        print("四机共用时钟")
        stats(s, d)
    s, h2 = adjust(s, d, [((0,3,4), 20, 'soft', 55), ((0,3,4), 3, 'soft', 40),
                           ((0,3,4), 2, 'cauchy', 65)], True, verbose)
    return s, d, times, h1+h2


def save_state(path, s, d, times):
    with Path(path).open("xb") as f:
        np.savez_compressed(f, lens=s.lens, R=s.R, t=s.t, A=s.A, b=s.b, X=s.X,
                            cam=d.cam, time=d.time, point=d.point, uv=d.uv, times=times)


def load_state(path):
    f = np.load(path, allow_pickle=False)
    return (State(*(f[k] for k in ("lens","R","t","A","b","X"))),
            Data(*(f[k] for k in ("cam","time","point","uv"))), f["times"])


def residual_table(path, s, d, times):
    r, depth = evaluate(s, d)
    rows = ([times[j], c, p, *uv, *res, np.linalg.norm(res), z] for c,j,p,uv,res,z in
            zip(d.cam, d.time, d.point, d.uv, r, depth))
    write_csv(path, ["frame","camera","feature","u_px","v_px","du_px","dv_px","err_px","depth_raw"], rows)
