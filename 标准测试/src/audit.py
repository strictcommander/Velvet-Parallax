"""从清单与预留图像核查帧序、分组和点号。此步骤只输出核对结果。"""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from common import CAMERAS, POINTS, load_meta, partition, write_csv, write_json
from comparison import read
from dots import rays
from measure import read_rig


def simultaneous(s, uv, folder):
    """对同一批预留观测比较三种整数错帧，正偏移表示第二台取后一帧。"""
    directions=np.full((*uv.shape[:-1],3),np.nan)
    centers=[]
    for c in range(4):
        t,p=np.where(np.isfinite(uv[:,c,:,0]))
        ctr,d=rays(uv[t,c,p],s.R[c],s.t[c],s.lens[c])
        centers.append(ctr)
        directions[t,c,p]=d
    trials,details=[],[]
    for c,b in combinations(range(4),2):
        samples=[]
        for t in range(1,len(uv)-1):
            if any(partition(i)!="blind" for i in (t-1,t,t+1)):
                continue
            for p in range(4):
                if np.isfinite(directions[t,c,p]).all() and np.isfinite(directions[t-1:t+2,b,p]).all():
                    samples.append([t,p])
        if not samples:
            raise ValueError(f"机位 {c} 和 {b} 的预留数据无共同观测")
        times,points=np.array(samples).T
        delta=centers[b]-centers[c]
        first=directions[times,c,points]
        med=[]
        for lag in (-1,0,1):
            second=directions[times+lag,b,points]
            error=np.abs(np.cross(first,second)@delta)
            left=np.linalg.norm((np.cross(second,delta)@s.R[c].T)[:,:2],axis=1)
            right=np.linalg.norm((np.cross(first,delta)@s.R[b].T)[:,:2],axis=1)
            e=.5*error*(s.lens[c,0]/left+s.lens[b,0]/right)
            med.append(np.median(e))
            details.extend([c,b,t,p+1,lag,t+lag,x] for t,p,x in zip(times,points,e))
        trials.append([c,b,len(np.unique(times)),len(samples),*med,int(np.argmin(med))-1])
    write_csv(folder/"同号帧核对.csv",["c1","c2","frames","points","minus1_px","zero_px","plus1_px","best_lag"],trials)
    write_csv(folder/"逐点错帧比较.csv",["c1","c2","frame1","point","lag","frame2","symmetric_epi_px"],details)
    if not all(r[-1]==0 for r in trials):
        raise ValueError("预留帧中有相机对的同号配对误差非最小")


def audit(root, result):
    meta,ts=load_meta(root)
    n=ts.shape[1]
    folder=result/"来源核查"
    folder.mkdir(exist_ok=False)
    optics=result/"相机标定"
    records=result/"测量证据"
    ref=result/"主翼定尺"
    hold=result/"盲测答案_单独保管"
    rig=read_rig(ref/"cameras_U.json")
    actual_cal={int(r["frame"]) for r in read(optics/"optical_frames.csv") if int(r["count"])>0}
    available_scale={int(r["frame"]) for r in read(ref/"主翼定尺.csv") if r["used"]=="1"}
    actual_key={int(r["frame"]) for r in read(hold/"尾翼距离.csv") if r["valid"]=="1"}
    with np.load(optics/"optical.npz",allow_pickle=False) as fit:
        if actual_cal!=set(fit["times"][fit["time"]]):
            raise ValueError("相机解与帧号表不一致")
        counts=np.bincount(fit["cam"],minlength=4)
    with np.load(optics/"initial.npz",allow_pickle=False) as init:
        initial=set(init["times"])
    if any(partition(t)!="optics" for t in initial|actual_cal):
        raise ValueError("混入预留帧")
    if any(partition(t)!="scale" for t in available_scale) or any(partition(t)!="blind" for t in actual_key):
        raise ValueError("定尺帧与盲测帧没有隔离")
    sync=read(optics/"sync.csv")
    matrix=np.array([[int(row[k+"_ns"]) for row in sync] for k in CAMERAS])
    if not np.array_equal(matrix,ts):
        raise ValueError("原始时钟核对失败")
    a=read(records/"anchors.csv")
    if any(partition(int(r["frame"]))=="blind" and
           any(partition(t)!="blind" for t in range(int(r["first"]),int(r["last"])+1)) for r in a):
        raise ValueError("盲测组的人工编号影响其他组")
    obs=read(result/"二维观测.csv")
    uv=np.full((n,4,4,2),np.nan)
    for r in obs:
        if r["confirmed"]=="1":
            t,c,p=int(r["frame"]),int(r["c"]),int(r["point"])-1
            if np.isfinite(uv[t,c,p]).any():
                raise ValueError("二维观测不唯一")
            uv[t,c,p]=float(r["u_px"]),float(r["v_px"])
    rows=[]
    for c,k in enumerate(CAMERAS):
        m=meta[c]
        rows.append([c,k,m["run_id"],m["frames_captured"],m["frames_saved"],m["dropped_save"],
                     m["incomplete"],m["sync"]["mode"],m["sync"]["trigger_source"],m["sync"]["t0_utc"],
                     m["tick_hz"],m["camera"]["fps"],m["camera"]["trigger_hz"],m["camera"]["exposure_us"],
                     1.e9/np.diff(ts[c]).mean(),counts[c],*np.isfinite(uv[:,c,:,0]).sum(axis=0)])
    write_csv(folder/"原片来源.csv",["c","camera","run","captured","saved","dropped","incomplete",
              "sync_mode","trigger","t0_utc","tick_hz","manifest_fps","manifest_trigger_hz","exposure_us",
              "observed_fps","spots_used","P1","P2","P3","P4"],rows)
    write_csv(folder/"逐帧用途.csv",["frame","partition","camera_initialization","camera_refinement",
              "scale_included","tail_distance_valid"],([t,partition(t),int(t in initial),int(t in actual_cal),
              int(t in available_scale),int(t in actual_key)] for t in range(n)))
    write_json(folder/"用途说明.json",{
        "groups":dict(Counter(partition(t) for t in range(n))),
        "frame_rule":"按原图从 0 编号。帧号除以 50 的余数为 0 至 29 时留给标定，30 至 39 留给定尺，40 至 49 留给核对。",
        "init_frames":len(initial),"final_frames":len(actual_cal),"scale_valid":len(available_scale),
        "holdout_distance_valid":len(actual_key),"anchors":len(a),"marker_order":list(POINTS),
        "image_source":"各相机目录中的 manifest.json、bmp/frames.csv 和 bmp/frame_*.bmp",
        "timing":"两组采集端启动时间不同。用各相机相对首帧的计时核查漂移。用预留帧的同名白点独立比较错开一帧和同号帧的对称极线距离。"
    })
    simultaneous(rig,uv,hold/"交叉核对")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("result",type=Path)
    audit(**vars(parser.parse_args()))
