"""在同一批圆心上逐组重算，分别记录相机拟合及取样对相对量的影响。"""

import argparse
import json
from pathlib import Path

import numpy as np

from common import partition, write_csv, write_json
from reference import jackknife
from measure import dataset, read_rig, quartiles
from triangulate import multi, status


def run(optics, observations, reference, alternative, out):
    info = json.loads((out/"汇总.json").read_text(encoding="utf-8"))
    scale = json.loads((reference/"基准.json").read_text(encoding="utf-8"))
    meta = json.loads((alternative/"标定敏感度.json").read_text(encoding="utf-8"))
    _, _, obs = dataset(optics, observations)
    uv = obs[...,3:5]
    nom = multi(read_rig(reference/"cameras_U.json"), uv)
    flags = status(nom)
    good = flags == "valid"
    n = len(uv)
    origin = info["reference_frame"]
    solutions = [multi(read_rig(alternative/f"camera_{i:02d}.json"), uv) for i in range(meta["groups"])]
    passed = np.stack([status(z)=="valid" for z in solutions]).sum(axis=0)
    stack = np.stack([z.position for z in solutions])
    drift = stack-stack[:,origin:origin+1,:,:]
    ux = jackknife(stack)
    ud = jackknife(drift)
    um = jackknife(np.linalg.norm(drift,axis=3))
    # 取样改变比例尺时，整条轨迹按同一个因子缩放，故位移分量的偏差高度相关。
    rel = scale["jackknife_10frame_U"]
    ax = np.abs(nom.position)*rel
    ad = np.abs(nom.position-nom.position[origin])*rel
    fields = ["frame","point","state","valid_refits","n_refits",
              "cal_X_U","cal_Y_U","cal_Z_U","cal_dX_U","cal_dY_U","cal_dZ_U","cal_displacement_U",
              "sampling_X_U","sampling_Y_U","sampling_Z_U","sampling_dX_U","sampling_dY_U","sampling_dZ_U"]
    rows = []
    for t,p in np.ndindex(good.shape):
        row = [t,p+1,flags[t,p],passed[t,p],len(solutions)]
        if good[t,p]:
            row.extend([*ux[t,p],*ud[t,p],um[t,p],*ax[t,p],*ad[t,p]])
        else:
            row.extend([None]*(len(fields)-len(row)))
        rows.append(row)
    write_csv(alternative/"坐标与位移敏感度.csv", fields, rows)
    write_json(alternative/"坐标说明.json", {
        "ref_frame": origin, "groups":len(solutions), "eligible":int(good.sum()),
        "all_refits_valid":int((good & (passed==len(solutions))).sum()),
        "changed_status":int(np.count_nonzero(np.where(good, passed < len(solutions), passed>0))),
        "cal_xyz_norm_U":quartiles(np.linalg.norm(ux[good],axis=1)),
        "cal_displacement_U":quartiles(um[good]),
        "cal": "在各次重标定后按相同定尺帧重新归一化。对名义有效的点，使用各次原始解计算删组敏感度，过线次数另列。",
        "sampling": "固定相机，按十帧块删一定尺量。用该相对变化量乘以各坐标或位移分量的绝对值。",
        "scope": "这两项可能相关，分别报告。无外部实测，未加入未知物理长度、系统像差、遮挡及结构变形等分量。"
    })
    blind = out/"盲测答案_单独保管"
    length = np.linalg.norm(stack[:,:,2]-stack[:,:,3],axis=2)
    base = np.linalg.norm(nom.position[:,2]-nom.position[:,3],axis=1)
    u = jackknife(length)
    eligibility = good[:,2] & good[:,3]
    rows = [[t,int(eligibility[t]),u[t] if eligibility[t] else None,base[t]*rel if eligibility[t] else None]
            for t in range(n) if partition(t)=="blind"]
    write_csv(blind/"尾翼距离敏感度.csv",["frame","valid","cal_U","sampling_U"],rows)
    if good[540,2] and good[549,2]:
        disp = np.linalg.norm(stack[:,549,2]-stack[:,540,2],axis=1)
        nominal = np.linalg.norm(nom.position[549,2]-nom.position[540,2])
        write_json(blind/"尾翼位移敏感度.json", {
            "point":3, "from_frame":540, "to_frame":549, "cal_U":float(jackknife(disp)),
            "sampling_U":float(nominal*rel), "physical_error":None
        })


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("optics","observations","reference","alternative","out"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
