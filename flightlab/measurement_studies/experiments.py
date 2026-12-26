"""独立数值试验入口。输出仅写入全新的结果目录。"""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import scipy

import design
from geometry import finite_difference, jacobian, rig
from precision import replicate, fault_study, motion


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def save(path, obj):
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def study(output, trials):
    output.mkdir()
    start = time.perf_counter()
    logs = dict(begin=now(), pid=os.getpid(), cpu=sorted(os.sched_getaffinity(0)),
                command=sys.argv, numpy=np.__version__, scipy=scipy.__version__,
                cv2=cv2.__version__, python=sys.version, trials=trials)
    print(logs, flush=True)
    args = (*rig(design.CAMERAS, design.TARGET), design.POINTS, design.TARGET, design.FOCAL)
    matrix = jacobian(*args).reshape(-1, 6)
    difference = float(np.max(np.abs(finite_difference(*args)-matrix)))
    if difference > 1e-6:
        raise ArithmeticError("解析导数与独立中心差分不符")
    logs["jacobian_max_abs"] = difference
    save(output / "axes.json", design.axes_trial())
    clocks = design.clocks()
    save(output / "clocks.json", clocks)
    designs = design.enumerate_designs()
    save(output / "designs.json", designs)
    print("枚举", len(designs["cameras"]), len(designs["layouts"]), designs["baselines"])
    print("固定点数优选", [(r["installation"], [s["unique"] for s in r["by_loss"]])
                         for r in designs["picks"]])
    print("固定相机数优选", [(r["cameras"], r["solvable"], r["full"])
                           for r in designs["preferred"]])
    p = design.POINTS
    c = design.CAMERAS
    data = {}
    # 固定噪声序列作成对比较。仅改第二机的时刻或外参时保持其他变量相同。
    for key, eyes, pts, dt, speed, yaw in (
        ("monocular", c[:1], p, 0, 0, 0),
        ("baseline_0.2", c[:2]*.1, p, 0, 0, 0),
        ("baseline_2", c[:2], p, 0, 0, 0),
        ("three", c[:3], p, 0, 0, 0),
        ("four", c[:4], p, 0, 0, 0),
        ("four_three_points", c[:4], p[[0, 5, 7]], 0, 0, 0),
        ("delay_100us", c[:4], p, 100, 20, 0),
        ("delay_1ms", c[:4], p, 1000, 20, 0),
        ("drift", c[:4], p, 0, 0, .04)):
        row = replicate(output / (key+".npz"), eyes, pts, trials, 107, dt, speed, yaw)
        data[key] = row
        print(key, row["status"], [row[k]["rate"] for k in
              ("position_coverage", "attitude_coverage", "joint_coverage") if k in row])
    save(output / "coverage.json", data)
    fault = fault_study(output / "fault.npz")
    save(output / "fault.json", fault)
    print("故障统计", fault)
    blur = motion()
    save(output / "blur.json", blur)
    print("曝光积分", len(blur), max(abs(x["sampling_bias_px"]) for x in blur))
    logs.update(end=now(), elapsed_s=time.perf_counter()-start)
    save(output / "run.json", logs)
    print(logs["elapsed_s"], "s", logs["end"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=2048)
    options = parser.parse_args()
    if options.trials < 1:
        parser.error("重复次数必须为正")
    study(options.output, options.trials)
