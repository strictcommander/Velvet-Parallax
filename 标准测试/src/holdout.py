"""使用封存的相机参数，单独生成盲测题、参考答案与双目交叉检验。"""

import argparse
from pathlib import Path

import numpy as np

from common import partition, write_csv, write_json
from measure import read_rig, dataset, quartiles
from model import project, apply
from triangulate import multi, status


def blind(frames, elapsed, s, uv, tasks, key):
    if not all(partition(t) == "blind" for t in frames):
        raise ValueError("盲测帧混用")
    tasks.mkdir(parents=True, exist_ok=False)
    key.mkdir(parents=True, exist_ok=False)
    questions = [[f"tail_{t:06d}", "distance", t, 3, t, 4, "U", int(540 <= t <= 549)] for t in frames]
    questions.append(["motion_540_549", "displacement", 540, 3, 549, 3, "U", 1])
    write_csv(tasks/"题目.csv", ["task","quantity","from_frame","from_point","to_frame","to_point","unit",
              "example"], questions)
    write_json(tasks/"规则.json", {
        "target": "手持飞机。以机头朝向为前，3 为右尾翼白圆心，4 为左尾翼白圆心。",
        "scale": "只按 scale 组主翼右、主翼左白圆心有效间距的中位数统一到 1 U。比例在预测前固定。",
        "distance": "同帧 3 和 4 的三维欧氏距离。第 540 至 549 帧为指定示例段。",
        "displacement": "3 号点在第 549 帧相对于第 540 帧的位移模长。",
        "protocol": "只向受测方分发题目、定尺规范和原始输入。先提交各题预测与有效状态，再由保管人比对。",
        "limits": "这是同次拍摄的相对交叉核对。无外部实测，不能判断毫米精度。"
    })
    # 只对预留帧两尾点求交，未读取主翼结果，也不引用跨帧姿态。
    a = multi(s, uv[:, :, 2:])
    flags = status(a)
    valid = flags == "valid"
    length = np.linalg.norm(a.position[:,1]-a.position[:,0], axis=1)
    ok = valid.all(axis=1)
    write_csv(key/"尾翼距离.csv", ["task","frame","time_s","valid","P3_state","P4_state","P3_views",
              "P4_views","P3_rms_px","P4_rms_px","raw_length_U","length_U","true_length","true_unit","error_to_truth"],
              ([f"tail_{t:06d}",t,elapsed[t],int(ok[j]),*flags[j],*a.count[j],*a.rms[j],
                length[j],length[j] if ok[j] else None,None,None,None] for j,t in enumerate(frames)))
    i, j = [int(np.flatnonzero(frames == t)[0]) for t in (540,549)]
    delta = a.position[j,0]-a.position[i,0]
    accepted = valid[i,0] and valid[j,0]
    v = delta if accepted else np.full(3, np.nan)
    write_csv(key/"尾翼位移.csv", ["task","from_frame","to_frame","dt_s","point","valid","state_first",
              "state_last","dX_U","dY_U","dZ_U","displacement_U","raw_dX_U","raw_dY_U","raw_dZ_U","truth","error_to_truth"],
              [["motion_540_549",540,549,elapsed[549]-elapsed[540],3,int(accepted),
                flags[i,0],flags[j,0],*v,np.linalg.norm(v),*delta,None,None]])
    example = ok & (frames >= 540) & (frames <= 549)
    write_json(key/"盲测参考.json", {
        "quantity": "P3 至 P4 的空间直线距离，单位 U", "input":len(frames), "valid":int(ok.sum()),
        "median_U":float(np.median(length[ok])), "sd_U":float(np.std(length[ok], ddof=1)),
        "example_count":int(example.sum()), "example_median_U":float(np.median(length[example])) if example.any() else None,
        "physical_length":None, "physical_unit":None, "physical_uncertainty":None,
        "limits":"尾翼距离与位移未设定尺度。参考值同样来自相机，未知的系统误差会影响两边。"
    })


def pairs(frames, s, uv, out):
    a = multi(s, uv, (0,1))
    b = multi(s, uv, (2,3))
    fa, fb = status(a), status(b)
    norm = np.linalg.norm(a.position-b.position, axis=2)
    ok = (fa == "valid") & (fb == "valid")
    write_csv(out/"双目分组核对.csv", ["frame","point","state_01","state_23","rms_01_px","rms_23_px",
              "X_01_raw_U","Y_01_raw_U","Z_01_raw_U","X_23_raw_U","Y_23_raw_U","Z_23_raw_U",
              "raw_difference_U","valid","difference_U"],
              ([t,p+1,fa[i,p],fb[i,p],a.rms[i,p],b.rms[i,p],*a.position[i,p],*b.position[i,p],norm[i,p],
                int(ok[i,p]),norm[i,p] if ok[i,p] else None] for i,t in enumerate(frames) for p in range(4)))
    return {"n":int(ok.sum()),"difference_U":quartiles(norm[ok])}


def leave_camera(frames, s, uv, out):
    rows = []
    values = []
    for c in range(4):
        a = multi(s, uv, tuple(j for j in range(4) if j != c))
        flags = status(a)
        xyz = apply(s.R[c], a.position)+s.t[c]
        prediction = np.full_like(uv[:,c], np.nan)
        mask = xyz[...,2] > 0
        prediction[mask] = project(xyz[mask], np.broadcast_to(s.lens[c], (mask.sum(),7)))
        r = uv[:,c]-prediction
        error = np.linalg.norm(r,axis=2)
        for i,t in enumerate(frames):
            for p in range(4):
                use = flags[i,p]=="valid" and np.isfinite(error[i,p])
                if use:
                    values.append(error[i,p])
                rows.append([t,p+1,c,flags[i,p],a.count[i,p],*uv[i,c,p],*prediction[i,p],*r[i,p],
                             error[i,p],int(use)])
    write_csv(out/"留一机核对.csv", ["frame","point","withheld_camera","fit_state","fit_views","u_px","v_px",
              "predicted_u_px","predicted_v_px","du_px","dv_px","err_px","eligible"], rows)
    return {"n":len(values),"error_px":quartiles(np.asarray(values))}


def run(optics, observations, reference, out):
    s = read_rig(reference/"cameras_U.json")
    stamps, _, obs = dataset(optics, observations)
    frames = np.array([t for t in range(len(obs)) if partition(t) == "blind"])
    elapsed = (stamps[:,0]-stamps[0,0])*1.e-9
    uv = obs[frames,:,:,3:5]
    key = out/"盲测答案_单独保管"
    blind(frames, elapsed, s, uv, out/"盲测题目", key)
    evidence = key/"交叉核对"
    evidence.mkdir(exist_ok=False)
    write_json(evidence/"汇总.json", {
        "pairs": pairs(frames, s, uv, evidence),
        "leave_one_out": leave_camera(frames, s, uv, evidence),
        "note": "相机参数和定尺均固定。双目组用 0、1 和 2、3 分别求同一点。留一机用其余两至三机求交再投至留出的相机。"
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("optics","observations","reference","out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
