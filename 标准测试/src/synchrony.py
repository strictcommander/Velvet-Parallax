"""用未定尺的标定帧角点，检验整数错帧。保留时钟原读数和相对首帧的时间。"""

import itertools
import numpy as np

from common import partition, CAMERAS, write_csv, write_json
from dots import rays


def pair_lag(s, uv, span=10):
    # 各物理相机时钟独立，先比较不依赖起始时刻的同名特征极线距离。
    dirs = np.full((*uv.shape[:-1], 3), np.nan)
    centers = []
    for c in range(4):
        a, b = np.where(np.isfinite(uv[:, c, :, 0]))
        ctr, lines = rays(uv[a,c,b], s.R[c], s.t[c], s.lens[c])
        dirs[a,c,b] = lines
        centers.append(ctr)
    scores = []
    for c1,c2 in itertools.combinations(range(4), 2):
        for offset in range(-span, span+1):
            ix = np.arange(max(0, -offset), len(uv)-max(offset, 0))
            a = dirs[ix, c1]
            b = dirs[ix+offset, c2]
            ok = np.isfinite(a[..., 0]+b[..., 0])
            a, b = a[ok], b[ok]
            t = centers[c1] - centers[c2]
            la = np.cross(b, t) @ s.R[c1].T
            lb = np.cross(a, t) @ s.R[c2].T
            err = abs(np.cross(a, b) @ t)
            e1 = err * s.lens[c1, 0] / np.linalg.norm(la[:, :2], axis=1)
            e2 = err * s.lens[c2, 0] / np.linalg.norm(lb[:, :2], axis=1)
            e = .5*(e1+e2)
            med, q90 = np.percentile(e, [50,90]) if len(e) else (np.nan, np.nan)
            scores.append([c1,c2,offset,len(e),int(np.any(ok, axis=1).sum()),med,q90])
    return np.array(scores)


def clock_table(path, meta, ts):
    relative = ts - ts[:, :1]
    span = np.ptp(relative, axis=0)
    rows = ([t, partition(t), relative[0,t]*1.e-9, *ts[:,t], *relative[:,t], span[t]] for t in range(ts.shape[1]))
    write_csv(path/"sync.csv", ["frame","partition","t_rel_s"] + [c+"_ns" for c in CAMERAS] +
              [c+"_elapsed_ns" for c in CAMERAS] + ["elapsed_spread_ns"], rows)
    write_json(path/"timebase.json", {
        "run": meta[0]["run_id"], "reference": CAMERAS[0], "units": "ns",
        "camera_order": list(CAMERAS), "manifest_sync": [m["sync"] for m in meta],
        "manifest_fps": [m["camera"]["fps"] for m in meta],
        "manifest_trigger_hz": [m["camera"]["trigger_hz"] for m in meta],
        "exposure_us": [m["camera"]["exposure_us"] for m in meta],
        "frames": ts.shape[1], "maximum_elapsed_spread_ns": int(span.max()),
        "average_interval_ns": np.diff(ts).mean(axis=1).tolist(),
        "observed_fps": (1.e9/np.diff(ts).mean(axis=1)).tolist(),
        "note": "相对首帧的计时差不能给出相机间绝对曝光延迟。"
    })
