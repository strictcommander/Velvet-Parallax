"""一帧一个点独立求交。不使用机身刚体距离、相邻帧坐标或未见点预测。"""

from dataclasses import dataclass

import numpy as np

from dots import rays
from model import apply, project


@dataclass
class Triangulation:
    count: np.ndarray
    position: np.ndarray
    reprojection: np.ndarray
    rms: np.ndarray
    peak: np.ndarray
    angle: np.ndarray
    depth: np.ndarray
    sensitivity: np.ndarray
    iterations: np.ndarray


def camera_centers(s):
    return -apply(s.R.transpose(0, 2, 1), s.t)


def multi(s, uv, cameras=(0, 1, 2, 3)):
    """uv 轴依次为原帧、相机、点号、像素。所有可见相机按原始像素误差等权。"""
    nt, nc, npnt, _ = uv.shape
    if not np.all(np.isfinite(uv[..., 0]) == np.isfinite(uv[..., 1])):
        raise ValueError("二维点缺一个分量")
    obs = uv.transpose(0, 2, 1, 3).reshape(-1, nc, 2)
    vis = np.isfinite(obs[..., 0]) & np.isin(np.arange(nc), cameras)
    n = vis.sum(axis=1)
    size = len(obs)
    results = [np.full((size, *shape), np.nan) for shape in
               ((3,), (nc, 2), (), (), (), (), (3,), ())]
    for bits in range(1, 1<<nc):
        cs = np.flatnonzero((bits >> np.arange(nc)) & 1)
        if len(cs) < 2:
            continue
        rows = np.flatnonzero(vis @ (1 << np.arange(nc)) == bits)
        if not len(rows):
            continue
        x = obs[rows][:, cs]
        dirs = []
        for i, c in enumerate(cs):
            ctr, ray = rays(x[:,i], s.R[c], s.t[c], s.lens[c])
            dirs.append(ray / np.linalg.norm(ray, axis=1)[:, None])
        v = np.stack(dirs, axis=1)
        pair = np.abs(v @ v.transpose(0,2,1))
        angle = np.rad2deg(np.arccos(np.clip(pair.min(axis=(1,2)), 0, 1)))
        results[4][rows] = angle
        Q = np.eye(3) - v[..., None] * v[:, :, None, :]
        H = Q.sum(axis=1)
        rhs = (Q @ camera_centers(s)[cs,:,None]).sum(axis=1)
        usable = np.linalg.eigvalsh(H)[:, 0] > 1.e-10
        rows, x = rows[usable], x[usable]
        if len(rows)==0:
            continue
        X = np.linalg.solve(H[usable], rhs[usable])[...,0]
        cam = np.tile(cs, len(rows))
        def model(X):
            xyz = apply(s.R[cs], X[:,None]) + s.t[cs]
            uv0, J, _ = project(xyz.reshape(-1, 3), s.lens[cam], True)
            err = uv0.reshape(x.shape)-x
            G = (J @ s.R[cam]).reshape(len(rows), -1, 3)
            return err, G, xyz[..., 2].min(axis=1)
        nit = np.zeros(len(rows))
        for step in range(24):
            e, g, _ = model(X)
            gt = g.transpose(0,2,1)
            inc = np.linalg.solve(gt @ g, gt @ e.reshape(len(rows), -1, 1))[..., 0]
            X -= inc
            success = np.linalg.norm(inc, axis=1) < 1.e-10
            nit[success & (nit==0)] = step+1
            if np.all(success):
                break
        e, g, zmin = model(X)
        sensitivity = np.sqrt(np.diagonal(np.linalg.inv(g.transpose(0,2,1) @ g), axis1=1, axis2=2))
        err = np.linalg.norm(e, axis=2)
        results[0][rows] = X
        results[1][rows[:,None], cs] = -e
        results[2][rows] = np.sqrt((err*err).mean(axis=1))
        results[3][rows] = err.max(axis=1)
        results[5][rows] = zmin
        results[6][rows] = sensitivity
        results[7][rows] = np.where(success, nit, -1)
    return Triangulation(n.reshape(nt, npnt),
                         *(r.reshape(nt, npnt, *r.shape[1:]) for r in results))


def status(result, limit_px=2., angle_limit=5.):
    flags = np.full(result.count.shape, "valid", dtype="<U26")
    flags[result.peak > limit_px] = "high_reprojection"
    flags[result.depth <= 0] = "behind_camera"
    flags[result.iterations < 1] = "no_convergence"
    flags[~np.isfinite(result.rms)] = "degenerate"
    flags[result.angle < angle_limit] = "small_intersection_angle"
    flags[result.count == 1] = "single_view"
    flags[result.count == 0] = "no_confirmed_center"
    return flags
