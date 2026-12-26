"""仅用标定组，生成散点自标定与相机同步审计记录。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

import calibration as cal
import dots
import model
import speckle
import tracks
from common import CAMERAS, SIZE, load_meta, partition, write_csv, write_json
from synchrony import clock_table, pair_lag
from triangulate import camera_centers


def identified(folder, anchor_file, n):
    a = tracks.load_features(folder)
    traces = tracks.segments(a)
    match = tracks.classify(a, traces, anchor_file)
    return tracks.observations(a, match, n)


def get_dots(root, path, initial, times, jobs):
    views = dots.views_of(initial, times)
    records = []
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = [(root, initial.X, view) for view in views]
        for i, result in enumerate(pool.map(dots.process, tasks, chunksize=3), 1):
            records.extend(result)
            if i % 100 == 0 or i == len(views):
                print("散点提取", i, len(records), "%.1f s" % (time.perf_counter()-start), flush=True)
    write_csv(path, ["frame", "camera", "idx", "u", "v", "radius", "contrast", "step"], records)


def camera_json(s, factor):
    return {
        "camera_order":list(CAMERAS), "size_px":list(SIZE),
        "lens_order":["f_px","cx_px","cy_px","k1","k2","p1","p2"],
        "lens":s.lens.tolist(), "R_world_to_camera":s.R.tolist(),
        "translation":(s.t/factor).tolist(), "camera_center":(camera_centers(s)/factor).tolist(),
        "model":"等像素焦距。X_camera = R @ X_world + translation。左上角像素中心为 (0,0)。"
    }


def fit(root, folder, anchor_file, out, jobs):
    out.mkdir(exist_ok=False, parents=True)
    meta, ts = load_meta(root)
    clock_table(out, meta, ts)
    obs = identified(folder, anchor_file, ts.shape[1])
    for t in range(len(obs)):
        if partition(t) != "optics":
            obs[t] = np.nan
    s, d, times, hist = cal.calibrate(obs)
    if any(partition(t) != "optics" for t in times):
        raise ValueError("标定帧分组不符")
    print("贴片角点初始解", len(times), len(d.cam), flush=True)
    cal.save_state(out/"initial.npz", s, d, times)
    cal.residual_table(out/"corner_residuals.csv", s, d, times)
    write_json(out/"initial_cost.json", hist)
    get_dots(root, out/"spots.csv", s, times, jobs)
    start = time.perf_counter()
    s, d, raw, ref, votes, audit = speckle.match(s, times, out/"spots.csv", verbose=True)
    cal.save_state(out/"radial.npz", s, d, times)
    # 只使用主翼和机身上的自然散点。固定各相机的轴比例为 1。
    s, hist = model.bundle(s, d, active=range(7), scale=.55, steps=450,
                           tol=1.e-9, require_convergence=True)
    speckle.summary(s, d)
    speckle.audit_files(out, s, d, raw, ref, votes, audit)
    write_json(out/"final_cost.json", hist)
    cal.save_state(out/"optical.npz", s, d, times)
    cal.residual_table(out/"spot_residuals.csv", s, d, times)
    write_csv(out/"optical_frames.csv", ["frame","count"],
              [[t, int(n)] for t, n in zip(times, np.bincount(d.time, minlength=len(times)))])
    info = camera_json(s, np.linalg.norm(s.t[1]))
    info["unit"] = "B"
    info["definition"] = "前两台相机光心间距为 1 B，物理长度未测。"
    write_json(out/"cameras_B.json", info)
    # 同步核验只用贴片外框，不用拟合散点的同点残差。
    scores = pair_lag(s, cal.corners(obs))
    write_csv(out/"offsets.csv", ["c1","c2","shift_of_c2","n_obs","n_frames",
              "median_symmetric_epi_px","p90_symmetric_epi_px"],
              ([*row[:5].astype(int), *row[5:]] for row in scores))
    for block in scores.reshape(6,-1,7):
        if block[np.nanargmin(block[:,5]),2] != 0:
            raise RuntimeError("同号帧未通过整数偏移验证")
    print("标定与同步核查已完成", "%.1f s" % (time.perf_counter()-start), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("anchor_file", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=5)
    a = parser.parse_args()
    fit(a.root, a.folder, a.anchor_file, a.out, a.jobs)
