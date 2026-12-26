"""评估专用进程。输入为全部已封存预测，仅读取指定样例的真值和公开标定。"""
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import numpy as np

from blind import SCHEMA, key, parse, records, require
from evaluation import score_records, observable
from geometry import camera, finite, so3, verify_projection


def audit(cams, index, folder):
    meta = parse((folder/"markers.json").read_bytes())
    require(meta["schema"]==SCHEMA, "标记表版本不匹配")
    markers = {p["point_id"]:finite(p["xyz_b_m"],(3,)) for p in meta["markers"]}
    require(markers and len(markers)==len(meta["markers"]), "真值缺少标记或标记重复")
    rows = records((folder/"frames.jsonl").read_bytes())
    require(len(rows)==len(index) and {key(r) for r in rows}==set(index), "真值未完整覆盖采集清单")
    details, clock = [], []
    max_impl = 0.
    for row in rows:
        k = key(row)
        c = cams[k[0]]
        pub = index[k]
        _, _, rc, tc = camera(c)
        for name in ("timestamp_ns","dropped"):
            require(name not in row or pub[name]==row[name], "公开信息与私区记录不同")
            row[name] = pub[name]
        row["C_w_m"] = (-rc.T@tc).tolist()
        clock.append(dict(camera_id=k[0],frame_id=k[1],delta_ns=row["t_mid_ns"]-pub["timestamp_ns"]))
        ps = row["points"]
        require(len(ps)==len(markers) and {p["point_id"] for p in ps}==set(markers),
                "真值缺少占位点或重复编号")
        rb, tb = so3(row["R_wb"]), finite(row["t_wb_m"],(3,))
        world = np.array([rb @ markers[p["point_id"]] + tb for p in ps])
        xy, z, impl = verify_projection(c, world)
        max_impl = max(max_impl, impl)
        for i,p in enumerate(ps):
            xyz_error = float(np.linalg.norm(finite(p["xyz_w_m"],(3,))-world[i]))
            ref = p["uv_px"]
            err = None
            if z[i]>0 and ref is not None:
                err = float(np.linalg.norm(finite(ref,(2,))-xy[i]))
            if p["visible"]:
                require(not pub["dropped"] and err is not None and p["reason"]=="visible",
                        "可见性与相机、时刻或坐标冲突")
                require(-.5<=ref[0]<c["width"] and -.5<=ref[1]<c["height"], "可见点出画")
            for v,lo,hi in p["support_runs"]:
                require(0<=v<c["height"] and 0<=lo<hi<=c["width"], "真值区域越界")
            details.append(dict(camera_id=k[0],frame_id=k[1],point_id=p["point_id"],
                                visible=p["visible"],reason=p["reason"],xyz_error_m=xyz_error,
                                projection_error_px=err,depth_m=float(z[i]),
                                support_pixels=sum(b-a for _,a,b in p["support_runs"])))
    finite_errors = [v["projection_error_px"] for v in details if v["projection_error_px"] is not None]
    maximum = max(finite_errors, default=None)
    position = max(d["xyz_error_m"] for d in details)
    return rows, dict(poses=len(rows), targets=len(details), projected=len(finite_errors),
                      world_max_m=position, opencv_difference_px=max_impl, projection_max_px=maximum,
                      rigid_ok=position<=1e-9, independent_projection_ok=max_impl<=1e-7,
                      public_calibration_agrees=maximum is not None and maximum<=1e-7,
                      clocks=clock, details=details)


def subviews(truth):
    """逐帧逐点按全部机位子集检查有无同刻独立射线，不用插值。"""
    cams = sorted({row["camera_id"] for row in truth})
    groups = {}
    for row in truth:
        for p in row["points"]:
            k = row["frame_id"], p["point_id"]
            a = groups.setdefault(k, {})
            if p["visible"]:
                a.setdefault(row["t_mid_ns"], []).append((row["camera_id"],row["C_w_m"],p["xyz_w_m"]))
    report = []
    for n in range(1,len(cams)+1):
        for subset in combinations(cams,n):
            flags = []
            for key_, times in groups.items():
                supported = [t for t,items in times.items()
                             if observable([c for name,c,_ in items if name in subset],items[0][2])]
                flags.append(dict(frame_id=key_[0],point_id=key_[1],times_ns=supported))
            report.append(dict(cameras=subset, total=len(flags),
                               solved=sum(bool(q["times_ns"]) for q in flags), records=flags))
    return report


def evaluate_group(refs, predictions, identity):
    """所有成员共享同一个只读真值对象与评分规则。历史成员也必须预先冻结。"""
    if not identity:
        require(all(p["point_id"] is None for entry in predictions for row in entry for p in row["points"]),
                "带物理编号的求解器须明确选择身份评估")
    reports = [score_records(refs, p) for p in predictions]
    best = max((v["summary"]["N"] for v in reports if v["summary"]["N"] is not None), default=None)
    for row in reports:
        s = row["summary"]
        n = s["N"]
        s.update(B=best, N_over_B=n/best if n is not None and best else None,
                 meets_95=20*n>=19*best if n is not None and best else None,
                 first_baseline=len(reports)==1 and n is not None, group_size=len(reports))
        s["scope"] = "physical_identity" if identity else "detection_only"
        s["support_complete"] = s["identity_verified"]
        if not identity:
            for name in ("N","B","N_over_B","meets_95","recognition_rate","wrong_id",
                         "id_switches","id_comparisons","correct_verified_subset","reacquired",
                         "correct_within_1px","correct_fraction_within_1px","truth_fraction_within_1px",
                         "matched_observable","matched_observable_rate","correct_error_px",
                         "declared_error_px","declared_fraction_within_1px","confusion_matrix"):
                s[name]=None
            s.update(first_baseline=False,identity_verified=False)
            for record in row["targets"]:
                record["correct"]=None
            for record in row["triangulation"]:
                record["matched_observable"]=None
            for record in row["returns"]:
                record["redetected_correct"]=record["first_return_correct"]=None
            for record in s["reacquisition"] or []:
                record["first_return_correct"]=record["first_redetection_correct"]=None
        eligible = [t for t in row["targets"] if t["visible"]]
        s["unique_physical_centers"] = sum(t["hits"]==1 for t in eligible)
        errors = [v["physical_error_px"] for v in row["observations"]
                  if v["physical_id"] is not None and v["status"]!="center_invisible"]
        s["physical_within_1px"] = sum(e<=1 for e in errors)
    return reports


def main():
    frozen = parse(sys.stdin.buffer.read())
    start = time.time_ns()
    require(frozen["jobs"] and all(j["frozen_ns"] <= start for j in frozen["jobs"]), "时序非法")
    refs, checks = audit(frozen["cameras"], {key(row):row for row in frozen["index"]}, Path("/truth"))
    sub = subviews(refs)
    reports = evaluate_group(refs, [job["predictions"] for job in frozen["jobs"]], frozen["identity"])
    print(json.dumps(dict(opened_ns=start, checks=checks, subsets=sub, reports=reports),
                     allow_nan=False, separators=(",",":")))


if __name__=="__main__":
    main()
