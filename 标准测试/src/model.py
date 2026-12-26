"""多相机束调整。光轴方向为正 Z，原始像素坐标左上中心为 (0,0)。"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from common import SIZE


def skew(x):
    a, b, c = x.T
    z = np.zeros_like(a)
    return np.stack((z, -c, b, c, z, -a, -b, a, z), axis=1).reshape(-1, 3, 3)


def apply(r, x):
    return (r @ x[..., None])[..., 0]


def default_lens(n):
    w, h = SIZE
    return np.tile([float(w), (w-1)/2, (h-1)/2, 0., 0., 0., 0.], (n, 1))


def project(x, lens, jac=False):
    """等像素焦距，二阶径向畸变与两项切向畸变。"""
    f, cx, cy, k1, k2, p1, p2 = lens.T
    a, b = (x[:, :2]/x[:, 2:]).T
    r = a*a+b*b
    radial = 1 + k1*r + k2*r*r
    ua = a*radial + 2*p1*a*b + p2*(r+2*a*a)
    vb = b*radial + p1*(r+2*b*b) + 2*p2*a*b
    uv = np.column_stack((f*ua+cx, f*vb+cy))
    if not jac:
        return uv
    d = 2*(k1+2*k2*r)
    da = radial + d*a*a + 2*p1*b + 6*p2*a
    db = radial + d*b*b + 6*p1*b + 2*p2*a
    dab = d*a*b + 2*p1*a + 2*p2*b
    Jx = np.column_stack((da, dab, -a*da-b*dab, dab, db, -a*dab-b*db)).reshape(-1, 2, 3)
    Jx *= (f/x[:, 2])[:, None, None]
    z = np.zeros_like(a)
    o = np.ones_like(a)
    Ji = np.column_stack([ua, o, z, f*a*r, f*a*r*r, f*2*a*b, f*(r+2*a*a),
                          vb, z, o, f*b*r, f*b*r*r, f*(r+2*b*b), f*2*a*b]).reshape(-1, 2, 7)
    return uv, Jx, Ji


@dataclass
class State:
    lens: np.ndarray
    R: np.ndarray
    t: np.ndarray
    A: np.ndarray
    b: np.ndarray
    X: np.ndarray
    # R,t 是世界到各相机的变换，A,b 是各时刻物体到世界的变换。

    def copy(self):
        return State(*(v.copy() for v in (self.lens, self.R, self.t, self.A, self.b, self.X)))


@dataclass
class Data:
    cam: np.ndarray
    time: np.ndarray
    point: np.ndarray
    uv: np.ndarray

    def select(self, valid):
        return Data(*(v[valid] for v in (self.cam, self.time, self.point, self.uv)))


def evaluate(s, d, jac=False):
    c, t, p = d.cam, d.time, d.point
    local = apply(s.A[t], s.X[p])
    rotated = apply(s.R[c], local+s.b[t])
    x = rotated + s.t[c]
    result = project(x, s.lens[c], jac=jac)
    if not jac:
        return result-d.uv, x[:, 2]
    uv, J, Ji = result
    JB = J @ s.R[c]
    JC = np.concatenate([-J @ skew(rotated), J], axis=2)
    JT = np.concatenate([-JB @ skew(local), JB], axis=2)
    JP = JB @ s.A[t]
    return uv-d.uv, x[:, 2], (Ji, JC, JT, JP)


def step_index(s, d, active, rig, structure, pose):
    index, base, n = [], [], 0
    for ids, length, width, use in (
        (d.cam, len(s.lens), 7, active), (d.cam, len(s.R), 6, range(6) if rig else []),
        (d.time, len(s.A), 6, range(6) if pose else []),
        (d.point, len(s.X), 3, range(3) if structure else [])):
        mask = np.zeros((length, width), bool)
        mask[:, list(use)] = True
        if len(base) == 1:
            mask[0] = False
        mask[~np.isin(np.arange(length), ids)] = False
        target = np.full(mask.shape, -1, dtype=int)
        target[mask] = n + np.arange(mask.sum())
        n += mask.sum()
        base.append(target)
        index.append(target[ids])
    ij = np.concatenate(index, axis=1)
    row, jj = np.nonzero(ij >= 0)
    col = ij[row, jj]
    return base, n, (row, jj, col)


def add_delta(s, delta, base):
    dt = np.r_[delta, 0.]
    li, rc, rt, xp = (dt[ix] for ix in base)
    return State(s.lens + li, Rotation.from_rotvec(rc[:, :3]).as_matrix() @ s.R,
                 s.t+rc[:, 3:], Rotation.from_rotvec(rt[:, :3]).as_matrix() @ s.A,
                 s.b+rt[:, 3:], s.X+xp)


def bundle(s, d, active=(0, 3, 4), rig=True, structure=True, pose=True, scale=2.,
           steps=60, method="cauchy", verbose=False, tol=1.e-10, require_convergence=False):
    """按二维残差范数采用稳健损失。所有输入观测都有残差记录。"""
    base, n, (row, jj, col) = step_index(s, d, active, rig, structure, pose)
    nobs = len(d.uv)
    rows = np.r_[2*row, 2*row+1]
    cols = np.r_[col, col]
    def loss(err):
        u = np.sum(err*err, axis=1)/(scale*scale)
        if method == "soft":
            return 2*(np.sqrt(1+u)-1).sum()*scale**2, (1+u)**(-.25)
        if method == "cauchy":
            return np.log1p(u).sum()*scale**2, (1+u)**(-.5)
        raise ValueError(method)
    lm = 1.e-3
    history = []
    for _ in range(steps):
        err, depth, J = evaluate(s, d, True)
        if np.min(depth) <= 0:
            raise ValueError("标定特征不在相机前方")
        cost, sw = loss(err)
        J = np.concatenate(J, axis=2) * sw[:, None, None]
        v = np.r_[J[row, 0, jj], J[row, 1, jj]]
        mat = coo_matrix((v, (rows, cols)), shape=(2*nobs, n)).tocsr()
        b = mat.T @ (err * sw[:, None]).ravel()
        h = (mat.T @ mat).tocsc()
        regularizer = diags(np.maximum(1.e-12, h.diagonal()), format='csc')
        if verbose:
            print("BA", len(history), round(cost, 3), round(np.median(np.linalg.norm(err, axis=1)), 4),
                  round(lm, 8), np.round(s.lens[:, 0]), flush=True)
        history.append(float(cost))
        # 全局相似变换自由度在解后显式规范化。阻尼仅用于求步长，不引入长度观测。
        for _trial in range(15):
            inc = spsolve(h + lm*regularizer, -b)
            trial = add_delta(s, inc, base)
            r, z = evaluate(trial, d)
            next_cost = loss(r)[0]
            if np.min(z) > 0 and np.min(trial.lens[:, 0]) > 0 and next_cost < cost:
                s = trial
                lm = max(1.e-12, lm/3)
                break
            if np.linalg.norm(inc) < 1.e-11:
                return s, history
            lm *= 6
        else:
            raise RuntimeError("束调整步长搜索失败")
        if cost-next_cost < tol*max(cost, 1.):
            return s, history
    if require_convergence:
        raise RuntimeError("束调整达到最大步数，未达到相对代价收敛标准")
    return s, history
