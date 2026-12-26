"""灰度等值线、椭圆环对比度。此步骤逐张图运行，不读取任何历史坐标。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from common import load_meta, read_frame, image_path, write_csv, partition, CAMERAS

# 同心椭圆上的灰度，分别量圆内、黑底和贴纸外侧，半径以拟合半轴为单位。
theta = np.arange(32) * (2 * np.pi / 32)
unit = np.stack([np.cos(theta), np.sin(theta)])
radii = np.array([0, .50, 1.60, 2.10, 3.5, 4.0, 4.6, 5.3, 6.1])
grid = (radii[:, None, None] * unit[None]).transpose(1, 0, 2).reshape(2, -1)


def find_islands(a):
    small = cv.resize(a, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    small = cv.GaussianBlur(small, (3, 3), .65)
    seeds = []
    for z in (36, 58, 88, 122, 164, 208):
        b = cv.threshold(small, z, 255, cv.THRESH_BINARY)[1]
        cs, tree = cv.findContours(b, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
        if tree is None:
            continue
        for i in np.flatnonzero(tree[0, :, 3] == -1):
            k = cs[i]
            if not 5 <= len(k) <= 240:
                continue
            x, y, w, h = cv.boundingRect(k)
            if min(w, h) < 3 or not 7 <= max(w, h) <= 60 or x*y == 0:
                continue
            area = cv.contourArea(k)
            if area < 12 or area < .72 * cv.contourArea(cv.convexHull(k)):
                continue
            (u, v), (mi, ma), deg = cv.fitEllipse(k)
            if not (mi > 1.3 and 6.0 < ma < 60 and mi / ma > .075 and
                    .67 < area / (.25 * np.pi * mi * ma) < 1.22):
                continue
            seeds.append([2*u+.5, 2*v+.5, 2*(mi+1), 2*(ma+1), deg, z])
    if not seeds:
        return np.empty((0, 11))
    s = np.array(seeds)
    co, si = np.cos(np.deg2rad(s[:, 4])), np.sin(np.deg2rad(s[:, 4]))
    T = np.stack([co, -si, si, co], axis=1).reshape(-1, 2, 2) * s[:, None, 2:4] * .5
    xy = s[:, :2, None] + T @ grid
    intens = cv.remap(a, xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32),
                      cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).reshape(len(s), -1, len(theta))
    white = np.mean(intens[:, :2], axis=(1, 2))
    black = np.median(intens[:, 2:4], axis=(1, 2))
    outer = np.max(intens[:, 4:], axis=1)
    ring = np.mean(np.maximum(intens[:, 2], intens[:, 3]) < .5*(white+black)[:, None], axis=1)
    surround = np.mean(outer > (black + .38*(white-black))[:, None], axis=1)
    bright = np.mean(outer, axis=1)
    score = (white-black)*ring*surround
    available = (white-black > 19) & (ring >= .60) & (surround >= .28) & (bright-black > 15)
    selected = []
    for i in np.argsort(-score):
        if not available[i]:
            continue
        selected.append(i)
        d2 = np.sum((s[:, :2]-s[i, :2])**2, axis=1)
        available[d2 < (.45*s[i, 3])**2] = False
    return np.column_stack([s, white, black, ring, surround, bright])[selected]


def process(job):
    root, c, t = job
    if not image_path(root, c, t).is_file():
        return (c, t, "missing", [])
    a = read_frame(root, c, t)
    return (c, t, "ok", find_islands(a).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    _, stamps = load_meta(args.root)
    args.folder.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    rows, files = [], []
    tasks = [(args.root, c, t) for c in range(4) for t in range(stamps.shape[1])]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for n, (c, t, state, raw) in enumerate(pool.map(process, tasks, chunksize=4), 1):
            files.append([t, partition(t), CAMERAS[c], stamps[c, t], state, len(raw)])
            for i, x in enumerate(raw):
                rows.append([c, t, i, *x])
            if n % 200 == 0 or n == len(tasks):
                print(n, len(rows), "%.1f s" % (time.perf_counter()-start), flush=True)
    write_csv(args.folder/"input.csv", ["frame", "partition", "camera", "tick_ns", "file_status", "count"], files)
    write_csv(args.folder/"islands.csv", ["c", "frame", "idx", "u", "v", "minor", "major", "theta",
              "level", "white", "black", "ring", "surround", "outside"], rows)


if __name__ == "__main__":
    main()
