"""沿图像灰度剖面定圆心。黑贴片外框独立提取，供无量纲相机自标定。"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from common import read_frame, write_csv


def angles(n):
    a = np.arange(n, dtype=float) * (2 * np.pi / n)
    return np.column_stack((np.cos(a), np.sin(a)))


DIRECTIONS = angles(96)
FINE = angles(192)
CIRCLE_R = np.arange(.04, 2.801, .020)
QUAD_R = np.arange(1.2, 6.51, .025)


def axes(e):
    angle = np.deg2rad(e[4])
    co, si = np.cos(angle), np.sin(angle)
    return np.array([[co, -si], [si, co]]) * (e[2:4] / 2)


def sample(image, xy):
    return cv.remap(image, np.ascontiguousarray(xy.astype('f')), None, cv.INTER_LINEAR,
                    borderMode=cv.BORDER_REPLICATE).astype(float)


def rays(im, e, d, radius):
    return sample(im, e[:2] + (d @ axes(e).T)[:, None] * radius[None, :, None])


def first_cross(profile, r, level):
    changed = profile >= level
    pos = np.argmax(changed, axis=1)
    good = (pos > 0) & (pos < len(r)-1)
    j = np.flatnonzero(good)
    k = pos[good]
    a = profile[j, k-1]
    b = profile[j, k]
    return j, r[k-1] + (level-a)*(r[k]-r[k-1])/(b-a)


def ellipse(im, seed):
    """联合多个完整闭合的等灰线。暗底与白点延展后粘连的开放弧不参加中心估计。"""
    e = seed[3:8].copy()
    T = axes(e)
    points = e[:2] + (DIRECTIONS @ T.T)[:, None, :] * CIRCLE_R[None, :, None]
    g = sample(im, points)
    light = np.median(g[:, :10])
    dark = np.median(np.min(g[:, 28:], axis=1))
    if light-dark < 18:
        return None
    fits = []
    for fraction in np.arange(.35, .851, .05):
        level = dark+fraction*(light-dark)
        i, rho = first_cross(-g, CIRCLE_R, -level)
        if len(i) != len(DIRECTIONS):
            continue
        xy = e[:2] + (DIRECTIONS*rho[:, None]) @ T.T
        if np.min(xy) <= 0. or np.any(xy >= np.array(im.shape[::-1])-1):
            continue
        (x, y), (mi, ma), theta = cv.fitEllipseDirect(np.float32(xy))
        if mi < 2.2 or ma < 11 or ma > 130 or mi/ma < .06:
            continue
        u = np.array([x, y, mi, ma, theta])
        q = (xy-u[:2]) @ np.linalg.inv(axes(u)).T
        error = np.sqrt(np.mean((np.linalg.norm(q, axis=1)-1.)**2))
        fits.append(np.r_[u, error, fraction])
    if len(fits) < 3:
        return None
    fits = np.array(fits)
    # 一致中心用各闭合轮廓中心的几何中位数。仅用实测点，外形轴取最接近半高的轮廓。
    centre = np.mean(fits[:, :2], axis=0)
    for _ in range(40):
        w = 1/np.sqrt(np.sum((fits[:, :2]-centre)**2, axis=1)+.01**2)
        new = (w @ fits[:, :2])/w.sum()
        if np.linalg.norm(new-centre)<1.e-5:
            centre = new
            break
        centre = new
    if np.linalg.norm(centre-e[:2]) > e[3]/3:
        return None
    spread = np.linalg.norm(fits[:, :2]-centre, axis=1)
    selected = fits[np.argmin(np.abs(fits[:, 6]-.5))]
    return np.r_[centre, selected[2:5], light, dark, 1., np.median(fits[:, 5]),
                 np.quantile(spread, .75), len(fits), fits[0, 6], fits[-1, 6]]


def quad(im, e):
    """先在圆归一化平面求四条边的方向，再用原像素剖面求亚像素边线交点。"""
    g = rays(im, e, FINE, QUAD_R)
    light, dark = e[5:7]
    level = dark + .43*(light-dark)
    idx, radius = first_cross(g, QUAD_R, level)
    if len(idx) < 80:
        return None
    p = FINE[idx] * radius[:, None]
    # 四条边在圆的局部仿射平面内近似垂直，以四倍角消除边号的歧义。
    dif = np.roll(p, -4, axis=0) - np.roll(p, 4, axis=0)
    a = np.arctan2(dif[:, 1], dif[:, 0])
    initial = np.angle(np.exp(4j*a).mean()) / 4
    normals = angles(4) @ np.array([[np.cos(initial), np.sin(initial)],
                                     [-np.sin(initial), np.cos(initial)]])
    T = axes(e)
    lines, quality = [], []
    for n in normals:
        x, y = p @ n, p @ np.array([-n[1], n[0]])
        keep = (x > 1.25) & (x < 5.2) & (abs(y) < 2.05)
        if np.count_nonzero(keep) < 12:
            return None
        loc = np.median(x[keep])
        choose = keep & (np.abs(x-loc)<.55)
        if np.count_nonzero(choose) < 10 or np.ptp(y[choose]) < 1.75:
            return None
        xy = p[choose] @ T.T + e[:2]
        v = cv.fitLine(np.float32(xy), cv.DIST_HUBER, .8, .001, .001).ravel()
        line = np.array([v[1], -v[0]], float)
        if line @ (T@n) < 0:
            line = -line
        # 在像素域取边两侧局部亮度的中值等灰线，避免四条边受光不同。
        tang = np.array([-line[1], line[0]])
        s = (xy-v[2:]) @ tang
        span = np.linspace(s.min(), s.max(), 40)
        xy0 = v[2:] + span[:, None] * tang
        rr = np.arange(-9, 9.01, .25)
        samples = sample(im, xy0[:, None] + rr[None, :, None] * line)
        lo, hi = np.median(samples[:, :10], axis=1), np.max(samples, axis=1)
        k, off = first_cross(samples - ((lo+hi)*.5)[:, None], rr, 0)
        reliable = (hi[k]-lo[k] > 20) & (np.abs(off)<5)
        if reliable.sum() < 20:
            return None
        edge = xy0[k[reliable]] + line*off[reliable, None]
        dx, dy, xx, yy = cv.fitLine(np.float32(edge), cv.DIST_HUBER, .7, .001, .001).ravel()
        z = np.array([dy, -dx, yy*dx-xx*dy], float)
        quality.append(np.median(np.abs(edge @ z[:2] + z[2])))
        lines.append(z)
    corner = np.cross(lines, np.roll(lines, -1, axis=0))
    if np.any(np.abs(corner[:, 2]) < .08):
        return None
    xy = corner[:, :2] / corner[:, 2:]
    shape = (xy - e[:2]) @ np.linalg.inv(T).T
    if not cv.isContourConvex(np.float32(shape)) or np.max(np.abs(shape)) > 8:
        return None
    ratio = abs(cv.contourArea(np.float32(shape))) / np.pi
    if not 4 < ratio < 32:
        return None
    return np.r_[xy.ravel(), ratio, max(quality)]


def prep(path):
    return np.loadtxt(path / "islands.csv", delimiter=",", skiprows=1, ndmin=2)


def process(job):
    root, c, t, seeds = job
    im = read_frame(root, c, t)
    out = []
    for r in seeds:
        e = ellipse(im, r)
        if e is not None:
            q = quad(im, e) if e[8] < .16 else None
            out.append([c, t, int(r[2]), *e[:10], *(q if q is not None else np.full(10, np.nan)), *e[10:]])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    a = prep(args.folder)
    sel = (a[:, 6]>=14) & ((a[:, 9]-a[:, 10])>=18)
    write_csv(args.folder/"screen.csv", ["c", "frame", "idx", "refine"],
              ([int(x), int(t), int(i), int(ok)] for (x,t,i), ok in zip(a[:, :3], sel)))
    groups = {}
    for r in a[sel]:
        groups.setdefault((int(r[0]), int(r[1])), []).append(r)
    jobs = ((args.root, c, t, arr) for (c, t), arr in groups.items())
    start = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for n, x in enumerate(pool.map(process, jobs, chunksize=4), 1):
            rows.extend(x)
            if n % 400 == 0 or n == len(groups):
                print(n, len(rows), "%.1f s" % (time.perf_counter()-start), flush=True)
    header = ["c", "frame", "idx", "u", "v", "minor", "major", "theta", "light", "dark",
              "arc", "radius_rms", "level_shift_px"] + [f"{d}{i}" for i in range(4) for d in "xy"] + ["area_ratio", "edge_dev_px", "n_levels", "lo", "hi"]
    write_csv(args.folder/"features.csv", header, rows)


if __name__ == "__main__":
    main()
