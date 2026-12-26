"""固定相机和相对尺度后，按同步帧单点求交、报告全量观测及失败状态。"""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from common import CAMERAS, POINTS, partition, write_csv, write_json
from reference import read_observations
from triangulate import multi, status, camera_centers


@dataclass
class Rig:
    lens: np.ndarray
    R: np.ndarray
    t: np.ndarray


def read_rig(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc["unit"] != "U" or tuple(doc["camera_order"]) != CAMERAS:
        raise ValueError("单位或机位顺序不符")
    s = Rig(*(np.array(doc[k]) for k in ("lens", "R_world_to_camera", "translation")))
    if not (np.allclose(camera_centers(s), doc["camera_center"]) and
            np.allclose(s.R[0], np.eye(3)) and np.allclose(s.t[0], 0) and
            np.allclose(np.linalg.det(s.R), 1) and
            np.allclose(s.R @ s.R.swapaxes(1, 2), np.eye(3), atol=1.e-10)):
        raise ValueError("外参不一致")
    return s


def dataset(optics, observations):
    with (optics/"sync.csv").open(encoding="utf-8-sig") as f:
        time = list(csv.DictReader(f))
    stamps = np.array([[int(r[c+"_ns"]) for c in CAMERAS] for r in time])
    if any(t != int(r["frame"]) or partition(t) != r["partition"] for t,r in enumerate(time)):
        raise ValueError("同步表与分组不一致")
    n = len(time)
    with (observations/"input.csv").open(encoding="utf-8-sig") as f:
        inputs = list(csv.DictReader(f))
    files = {(int(r["frame"]), CAMERAS.index(r["camera"])):r for r in inputs}
    if len(files) != n*4 or len(inputs) != n*4:
        raise ValueError("原始图像清单不完整")
    for (t,c), r in files.items():
        if int(r["tick_ns"]) != stamps[t,c]:
            raise ValueError("时间戳与图像不匹配")
    observations = read_observations(observations, range(n), (1, 2, 3, 4))
    return stamps, files, observations


def ranges(values):
    for state in np.unique(values):
        idx = np.flatnonzero(values == state)
        for group in np.split(idx, np.flatnonzero(np.diff(idx)>1)+1):
            yield int(group[0]), int(group[-1]), len(group), state


def layer_2d(out, stamps, files, obs, tri, flags):
    def rows():
        for t, c, p in np.ndindex(obs.shape[:3]):
            r = obs[t,c,p]
            seen = np.isfinite(r[3])
            file = files[t,c]["file_status"]
            if seen and file != "ok":
                raise ValueError("原图缺失却存在量测")
            state = "confirmed" if seen else ("no_confirmed_center" if file == "ok" else "missing_file")
            err = tri.reprojection[t,p,c]
            yield [t, partition(t), c, CAMERAS[c], stamps[t,c], p+1, POINTS[p], file, int(seen), state,
                   int(r[2]) if seen else None, *r[3:8], r[11], r[12], int(r[23]) if seen else None,
                   *err, np.linalg.norm(err), flags[t,p]]
    write_csv(out/"二维观测.csv", ["frame","partition","c","camera","timestamp_ns","point","name",
              "file","confirmed","state","candidate","u_px","v_px","minor_px","major_px","angle_deg",
              "profile_rms_ratio","level_spread_px","n_profiles","du_px","dv_px","err_px","state_3d"], rows())


def layer_3d(out, elapsed, obs, tri, flags):
    n = len(obs)
    ok = flags == "valid"
    optical = np.array([partition(t) == "optics" for t in range(n)])
    reference = int(np.flatnonzero(optical & ok.all(axis=1))[0])
    pos = np.where(ok[...,None], tri.position, np.nan)
    shift = pos - pos[reference]
    step = np.full_like(pos, np.nan)
    step[1:] = pos[1:]-pos[:-1]
    header = ["frame","time_s","partition","point","name","n_views","views","valid","state",
              "X_U","Y_U","Z_U","ref_frame","dX_U","dY_U","dZ_U","displacement_U",
              "step_X_U","step_Y_U","step_Z_U","step_U","rms_px","peak_px","max_angle_deg",
              "min_depth_U","sd_X_U_per_px","sd_Y_U_per_px","sd_Z_U_per_px","iterations",
              "raw_X_U","raw_Y_U","raw_Z_U","ground_truth_error_U"]
    rows = []
    for t,p in np.ndindex(flags.shape):
        views = "+".join("C"+str(c) for c in np.flatnonzero(np.isfinite(obs[t,:,p,3])))
        rows.append([t, elapsed[t], partition(t), p+1, POINTS[p], tri.count[t,p], views, int(ok[t,p]),
                     flags[t,p], *pos[t,p], reference, *shift[t,p], np.linalg.norm(shift[t,p]),
                     *step[t,p], np.linalg.norm(step[t,p]), tri.rms[t,p], tri.peak[t,p], tri.angle[t,p],
                     tri.depth[t,p], *tri.sensitivity[t,p], tri.iterations[t,p], *tri.position[t,p], None])
    write_csv(out/"四点轨迹.csv", header, rows)
    write_csv(out/"多机未通过.csv", header, (row for row in rows if row[5] >= 2 and not row[7]))
    write_csv(out/"同步帧概览.csv", ["frame","time_s","partition","valid_points","complete",
              "P1","P2","P3","P4","n_views_P1","n_views_P2","n_views_P3","n_views_P4"],
              ([t, elapsed[t], partition(t), ok[t].sum(), int(ok[t].all()), *flags[t], *tri.count[t]]
               for t in range(n)))
    rows = []
    for p in range(4):
        rows.extend([p+1, POINTS[p], *segment] for segment in ranges(flags[:, p]))
    rows.extend(["all", "四点同时有效", *segment] for segment in ranges(ok.all(axis=1).astype(int)))
    write_csv(out/"连续区间.csv", ["point","name","first","last","n","state"],
              sorted(rows, key=lambda r:(str(r[0]), r[2])))
    return reference


def quartiles(values):
    v = values[np.isfinite(values)]
    if not len(v):
        return None
    return dict(zip(("median", "p95", "max"), np.percentile(v, [50,95,100]).tolist()))


def counts(tri, flags, mask):
    ok = flags[mask] == "valid"
    order, frequency = np.unique(flags[mask], return_counts=True)
    return {
        "frames": int(mask.sum()), "valid_3d": int(ok.sum()), "valid_by_point": ok.sum(axis=0).tolist(),
        "frames_by_valid_point_count": np.bincount(ok.sum(axis=1), minlength=5).tolist(),
        "frames_with_all_4": int(ok.all(axis=1).sum()),
        "frames_with_all_4_in_every_camera": int(((tri.count[mask]==4)&ok).all(axis=1).sum()),
        "observations_by_views": np.bincount(tri.count[mask].ravel(), minlength=5).tolist(),
        "valid_by_views": np.bincount(tri.count[mask][ok], minlength=5).tolist(),
        "statuses": dict(zip(order.tolist(), frequency.tolist())),
        "rms_px_valid": quartiles(tri.rms[mask][ok]), "rms_px_all_solved": quartiles(tri.rms[mask]),
        "peak_px_all_solved": quartiles(tri.peak[mask]), "angle_deg_valid":quartiles(tri.angle[mask][ok])
    }


def run(optics, observations, reference, out):
    s = read_rig(reference/"cameras_U.json")
    stamps, files, obs = dataset(optics, observations)
    elapsed = (stamps[:,0] - stamps[0,0])*1.e-9
    tri = multi(s, obs[...,3:5])
    flags = status(tri)
    out.mkdir(parents=True, exist_ok=True)
    layer_2d(out, stamps, files, obs, tri, flags)
    ref = layer_3d(out, elapsed, obs, tri, flags)
    summary = {
        "unit": "U", "reference_frame": ref, "numbering_from": 0, "elapsed_s": float(elapsed[-1]),
        "coordinates": "相机 0 光心为原点。X 朝画面右，Y 朝画面下，Z 沿前方光轴。",
        "definition": "1 U 为定尺组主翼上两个白圆心的三维距离中位数。未测实际长度。",
        "points": list(POINTS), "confirmed_2d": int(tri.count.sum()),
        "criteria": "每点至少两机，收敛、正深度、最大锐交角至少 5 度，各机二维重投影误差均不大于 2 px。",
        "error": "重投影是像素一致性。坐标敏感度按每个像素分量独立、标准差 1 px 的线性传播计算。没有外部真值。",
        "total": counts(tri, flags, np.ones(len(obs), bool))
    }
    for name in ("optics","scale","blind"):
        mask = np.array([partition(t)==name for t in range(len(obs))])
        summary[name] = counts(tri, flags, mask)
    write_json(out/"汇总.json", summary)
    print("已测量", len(obs), "帧，四点同时有效", summary["total"]["frames_with_all_4"],
          "帧，位移起点", ref, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("optics","observations","reference","out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
