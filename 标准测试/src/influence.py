"""固定原始散点对应，逐组移除标定帧、重新联合求相机与结构。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from calibration import load_state
from common import partition, write_csv, write_json
from fit import camera_json
from model import bundle, evaluate
from reference import candidates, jackknife, scale_length


def refit(task):
    path, group, omitted, uv, selected = task
    s, d, times = load_state(path)
    mask = ~np.isin(times[d.time], omitted)
    fit = d.select(mask)
    if len(np.unique(fit.cam)) != 4 or any(partition(t) != "optics" for t in times[fit.time]):
        raise ValueError("重标定的机位数或用途不符")
    alt, history = bundle(s, fit, active=range(7), scale=.55, steps=450,
                          tol=1.e-9, require_convergence=True)
    err, depth = evaluate(alt, fit)
    if np.min(depth) <= 0:
        raise RuntimeError(f"第 {group} 组需要复查收敛")
    tri, flags, lengths, valid = scale_length(alt, uv)
    if not np.all(np.isfinite(lengths[selected])) or np.any(tri.depth[selected] <= 0):
        raise ValueError("有定尺点未能重建")
    # 比较同一批定尺记录，阈值过线变化另列，避免换样本之后混入取样差异。
    unit = np.median(lengths[selected])
    base = np.linalg.norm(alt.t[1])
    out = camera_json(alt, unit)
    out.update(unit="U", group=group, omitted=omitted.tolist(), U_in_B=float(unit/base),
               changes=int((valid != selected).sum()), iterations=len(history),
               n=int(mask.sum()), median_px=float(np.median(np.linalg.norm(err, axis=1))))
    return out


def run(optics, observations, reference, out, jobs):
    path = optics/"optical.npz"
    s, d, times = load_state(path)
    support = np.unique(times[d.time])
    frames, uv = candidates(optics, observations)
    meta = json.loads((reference/"基准.json").read_text(encoding="utf-8"))
    selected = np.isin(frames, meta["frames_used"])
    if not np.array_equal(selected, scale_length(s, uv)[3]):
        raise ValueError("定尺样本发生变化")
    out.mkdir(parents=True, exist_ok=False)
    groups = np.array_split(support, 10)
    tasks = [(path, i, omit, uv, selected) for i,omit in enumerate(groups)]
    start = time.perf_counter()
    records = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for r in pool.map(refit, tasks):
            print("标定留组", r["group"], "步数", r["iterations"], "尺度", r["U_in_B"],
                  "累计 %.1f s" % (time.perf_counter()-start), flush=True)
            records.append(r)
            write_json(out/f"camera_{r['group']:02d}.json", r)
    y = np.array([r["U_in_B"] for r in records])
    write_csv(out/"重标定.csv", ["group", "first", "last", "n_omitted", "n_obs", "steps",
              "median_px", "changed_scale_flags", "U_in_B", "difference_B"],
              ([r["group"], r["omitted"][0], r["omitted"][-1], len(r["omitted"]), r["n"],
                r["iterations"], r["median_px"], r["changes"], r["U_in_B"], r["U_in_B"]-meta["U_in_B"]]
               for r in records))
    write_json(out/"标定敏感度.json", {
        "groups": len(groups), "frames": len(support),
        "leave_group_out_range_B": [float(y.min()), float(y.max())],
        "jackknife_B": float(jackknife(y)), "jackknife_U": float(jackknife(y)/meta["U_in_B"]),
        "description": "按实际参与标定的帧号排序分成近等量的十组，依次去掉一组重解。对应关系、初值与定尺样本固定。",
        "limits": "表征本次数据和相机模型下的相对敏感度，未包含模型偏差、形变、人工编号错误和曝光同步偏差。"
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("optics", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    a = parser.parse_args()
    run(a.optics, a.observations, a.reference, a.out, a.jobs)
