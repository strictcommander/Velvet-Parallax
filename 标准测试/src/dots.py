"""在主翼、机身和机鼻上量取自然黑点，四块黑贴片均不作为散点。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from common import partition, read_frame, SIZE, write_csv
from calibration import load_state
from model import project, apply

# 相对初始机体坐标中的宽松搜索盒，只限定扫描区域。无长度观测、姿态或刚度约束。
REGIONS = [
    ((-.92, .92), (-.16, .16), (-.07, .18)),
    ((-.10, .10), (-.46, .51), (-.09, .19)),
]
VOLUMES = [np.array(list(product(*limits))) for limits in REGIONS]


def views_of(s, times, include=None):
    views = []
    for j, t in enumerate(times):
        if partition(t) != "optics":
            raise ValueError("非标定帧进入标定提取过程")
        for c in range(4):
            if include is not None and (j, c) not in include:
                continue
            R = s.R[c] @ s.A[j]
            T = s.R[c] @ s.b[j]+s.t[c]
            C = -R.T @ T
            if C[2]/np.linalg.norm(C) > .11:
                views.append((j, c, int(t), R, T, s.lens[c]))
    return views


def projection(x, r, t, lens):
    return project(x @ r.T + t, np.broadcast_to(lens, (len(x), 7)))


def rays(xy, R, T, lens):
    p = np.c_[(xy-lens[1:3])/lens[0], np.ones(len(xy))]
    pars = np.broadcast_to(lens, (len(xy), 7))
    for _ in range(12):
        uv, J, _ = project(p, pars, True)
        v = uv-xy
        if np.max(np.abs(v), initial=0.) < 1.e-8:
            break
        p[:, :2] -= np.linalg.solve(J[:, :, :2], v[..., None])[..., 0]
    else:
        raise RuntimeError("畸变逆解未收敛")
    direction = p @ R
    return -R.T @ T, direction


def search_area(R, T, lens, stickers):
    w, h = SIZE
    m = np.zeros((h, w), np.uint8)
    for v in VOLUMES:
        poly = np.round(projection(v, R, T, lens)).astype('i')
        cv.fillConvexPoly(m, cv.convexHull(poly), 255)
    for quad in stickers.reshape(-1, 4, 3):
        expanded = quad.mean(axis=0) + 1.12*(quad-quad.mean(axis=0))
        poly = np.round(projection(expanded, R, T, lens)).astype('i')
        cv.fillConvexPoly(m, cv.convexHull(poly), 0)
    return m


def extract(im, mask):
    """高斯差极大值和局部灰度亏损质心。剔除背景不足以围成暗斑的极大值。"""
    x, y, w, h = cv.boundingRect(mask)
    if w < 32 or h < 32:
        return np.zeros((0, 5))
    roi = im[y:y+h, x:x+w]
    m = mask[y:y+h, x:x+w]
    a = cv.GaussianBlur(roi, (7,7), 1.25)
    b = cv.GaussianBlur(roi, (25,25), 5.)
    dog = cv.subtract(b, a)
    yy, xx = np.where((dog == cv.dilate(dog, np.ones((7,7), 'uint8'))) & (dog >= 12) &
                      (m > 0) & (b > 45))
    if len(xx) == 0:
        return np.zeros((0, 5))
    p = np.stack([xx+x, yy+y], axis=1).astype(float)
    # 用环形取样区估计各点局部纸面反射强度，避免跨光照区域取固定阈值。
    angle = np.arange(40) * np.pi/20
    disk = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    direction = disk[None, :, :]*np.array([8., 12., 16.])[:, None, None]
    outer = cv.remap(im, np.float32(p[:, None]+direction.reshape(1, -1, 2)), None,
                     cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).reshape(len(p), -1, 40)
    top = np.max(outer, axis=1)
    ctr = a[yy, xx].astype(float)
    white = np.median(top, axis=1)
    keep = (white-ctr > 22) & ((top > (ctr+.40*(white-ctr))[:,None]).mean(axis=1) >= .83)
    p0, ctr, white = p[keep], ctr[keep], white[keep]
    if len(p0) == 0:
        return np.zeros((0, 5))
    offsets = np.mgrid[-12:13, -12:13].reshape(2, -1).T.astype(float)
    dist = np.sum(offsets**2, axis=1)
    p = p0.copy()
    for _ in range(4):
        samples = cv.remap(im, np.float32(p[:, None]+offsets), None,
                           cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype(float)
        dark = np.minimum(ctr, np.min(samples[:, dist<=5], axis=1))
        cutoff = white-.18*(white-dark)
        deficit = np.maximum(0, cutoff[:, None]-samples)
        weights = deficit * np.exp(-.5*dist/5.5**2)
        mass = weights.sum(axis=1)
        delta = np.divide(weights @ offsets, mass[:, None], out=np.zeros_like(p), where=mass[:, None]>0)
        p = p+delta
    radius = np.sqrt((weights @ dist)/np.maximum(1., mass))
    keep = ((mass>120) & (np.linalg.norm(p-p0, axis=1) < 5.) & (radius>1.) & (radius<7.8) &
            (np.linalg.norm(delta, axis=1) < .48))
    return np.column_stack([p, radius, white-dark, np.linalg.norm(delta, axis=1)])[keep]


def process(job):
    root, x, view = job
    j, c, t, R, T, lens = view
    im = read_frame(root, c, t)
    mask = search_area(R, T, lens, x)
    candidates = extract(im, mask)
    return [[t, c, i, *row] for i, row in enumerate(candidates)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    s, d, times = load_state(args.initial)
    views = views_of(s, times)
    rows = []
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for n, x in enumerate(pool.map(process, [(args.root, s.X, v) for v in views], chunksize=3), 1):
            rows.extend(x)
            if n % 100 == 0 or n == len(views):
                print(n, len(rows), "%.1f s" % (time.perf_counter()-start), flush=True)
    write_csv(args.output, ["frame", "camera", "idx", "u", "v", "radius", "contrast", "step"], rows)


if __name__ == "__main__":
    main()
