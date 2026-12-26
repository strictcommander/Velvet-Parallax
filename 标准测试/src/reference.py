"""只读定尺组主翼两个白点。相机基线 B 和翼上两点距离 U 都没有物理单位。"""

import argparse
import csv
from pathlib import Path

import numpy as np

from calibration import load_state
from common import partition, write_csv, write_json
from fit import camera_json
from triangulate import multi, status


def read_observations(folder, frames, points):
    """按帧和点号提取独立量得的像素。轨段只提供编号，不提供预测坐标。"""
    frame_ix = {int(f): i for i, f in enumerate(frames)}
    point_ix = {p: j for j, p in enumerate(points)}
    with (folder/"identity.csv").open(encoding="utf-8-sig") as stream:
        names = {}
        for row in csv.DictReader(stream):
            t = int(row["frame"])
            if row["partition"] != partition(t):
                raise ValueError("观测分组不一致")
            if t in frame_ix and row["status"] == "assigned" and int(row["point"]) in point_ix:
                key = (int(row["c"]), t, int(row["idx"]))
                if key in names:
                    raise ValueError("候选重复")
                names[key] = point_ix[int(row["point"])]
    out = np.full((len(frames), 4, len(points), 26), np.nan)
    with (folder/"features.csv").open(encoding="utf-8-sig") as stream:
        data = csv.reader(stream)
        if next(data)[:5] != ["c", "frame", "idx", "u", "v"]:
            raise ValueError("特征列不符")
        for row in data:
            c, t, k = key = tuple(map(int, row[:3]))
            if key not in names:
                continue
            j = names.pop(key)
            target = out[frame_ix[t], c, j]
            if np.isfinite(target[0]):
                raise ValueError("同一视图内同一点有多次测量")
            target[:] = [float(x) if x else np.nan for x in row]
            if not np.isfinite(target[3:5]).all():
                raise ValueError("缺圆心")
    if names:
        raise ValueError("缺少身份对应的候选")
    return out


def candidates(optics, observations):
    records = []
    with (optics/"sync.csv").open(encoding="utf-8-sig") as fp:
        for t, row in enumerate(csv.DictReader(fp)):
            if t != int(row["frame"]) or partition(t) != row["partition"]:
                raise ValueError("同步表错误")
            if partition(t) == "scale":
                records.append(t)
    frames = np.array(records, dtype=int)
    uv = read_observations(observations, frames, (1, 2))[:, :, :, 3:5]
    return frames, uv


def jackknife(values):
    """按可用时间块逐块留出，描述估计量对取样区段的敏感性。"""
    n = len(values)
    if n < 2:
        raise ValueError("可用块不足")
    return np.sqrt((n-1)/n*np.sum((values-np.mean(values, axis=0))**2, axis=0))


def scale_length(s, uv):
    if uv.shape[1:] != (4, 2, 2):
        raise ValueError("定尺只允许四机主翼两点")
    result = multi(s, uv)
    flags = status(result)
    lengths = np.linalg.norm(result.position[:, 0]-result.position[:, 1], axis=1)
    valid = (flags == "valid").all(axis=1)
    if valid.sum() < 2:
        raise ValueError("主翼定尺观测不足")
    return result, flags, lengths, valid


def define(optics, observations, out):
    s, d, times = load_state(optics/"optical.npz")
    if any(partition(int(t)) != "optics" for t in times):
        raise ValueError("相机标定使用了预留帧")
    frames, uv = candidates(optics, observations)
    result, flags, lengths, used = scale_length(s, uv)
    base = np.linalg.norm(s.t[1])
    unit = np.median(lengths[used])
    if not np.isfinite(unit + base) or min(unit, base) <= 0:
        raise ValueError("相对尺度无效")
    y = lengths/base
    blocks = frames//10
    rows, medians = [], []
    for i in np.unique(blocks):
        inside = used & (blocks == i)
        outside = used & (blocks != i)
        drop = np.median(y[outside]) if inside.any() and outside.any() else np.nan
        if np.isfinite(drop):
            medians.append(drop)
        rows.append([i*10, i*10+9, inside.sum(), np.median(y[inside]) if inside.any() else np.nan, drop])
    sensitivity = jackknife(np.array(medians))
    model = {
        "unit": "U", "definition": "定尺组中有效主翼右、主翼左白圆心距离的中位数定义为 1 U。",
        "base": "B 为相机 0 与相机 1 的光心距离，仅用作未定尺的坐标单位。",
        "source": "scale 组主翼两点的同步图像，逐帧独立三角测量。",
        "physical_length": None, "physical_unit": None, "physical_standard_uncertainty": None,
        "raw_per_U": float(unit), "raw_per_B": float(base), "U_in_B": float(unit/base),
        "n_input": len(frames), "n_used": int(used.sum()), "blocks_used": len(medians),
        "frames_used": frames[used].tolist(),
        "sample_sd_B": float(np.std(y[used], ddof=1)), "sample_sd_U": float(np.std(lengths[used]/unit, ddof=1)),
        "sample_p025_p975_B": np.percentile(y[used], [2.5, 97.5]).tolist(),
        "jackknife_10frame_B": float(sensitivity), "jackknife_10frame_U": float(sensitivity*base/unit),
        "note": "逐块删一法固定相机参数。时间块未必独立，块间敏感度和帧间样本标准差不代表物理精度。"
    }
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"主翼定尺.csv", ["frame", "used", "P1_state", "P2_state", "P1_views", "P2_views",
              "P1_peak_px", "P2_peak_px", "raw_length_B", "raw_length_U", "accepted_B", "difference_U"],
              ([t, int(used[i]), *flags[i], *result.count[i], *result.peak[i], y[i], lengths[i]/unit,
                y[i] if used[i] else None, lengths[i]/unit-1 if used[i] else None] for i,t in enumerate(frames)))
    write_csv(out/"分块定尺.csv", ["first", "last", "n", "median_B", "leave_block_out_median_B"], rows)
    write_csv(out/"主翼像点.csv", ["frame", "c", "point", "u_px", "v_px"],
              ([t, c, p+1, *uv[j, c, p]] for j, t in enumerate(frames) for c in range(4) for p in range(2)))
    cameras = camera_json(s, unit)
    cameras.update(unit="U", definition=model["definition"])
    write_json(out/"cameras_U.json", cameras)
    write_json(out/"基准.json", model)
    print("定尺组", len(frames), "采用", int(used.sum()), "1 U =", unit/base, "B", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("optics", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    define(a.optics, a.observations, a.out)
