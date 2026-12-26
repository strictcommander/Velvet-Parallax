"""复算封存的实测量、跨解身份交集、再出现与可观测性，保留所有分歧。"""
import os
from collections import Counter
from pathlib import Path
import time

import numpy as np

from field_io import (arrays, check_csv, check_json, checks, distance, load_input, metric, pixels,
                      project, rate, read, require, save, summary, table)


def raw_links(ref, alt):
    """仅用原始峰编号连接两套结果。峰的机位、帧和质心必须完全一致。"""
    ia,ib=ref["ids"],alt["ids"]
    flat_a,flat_b=np.flatnonzero(ia>=0),np.flatnonzero(ib>=0)
    _,left,right=np.intersect1d(ia.ravel()[flat_a],ib.ravel()[flat_b],
                                assume_unique=True,return_indices=True)
    left,right=flat_a[left],flat_b[right]
    require(np.array_equal(left//ia.shape[2],right//ib.shape[2]),"同一原峰出现在不同相机或时刻")
    require(np.array_equal(ref["obs"].reshape(-1,2)[left],alt["obs"].reshape(-1,2)[right]),
            "同一原峰的像素位置不同")
    link=np.full(ia.shape,-1,np.int32)
    link.ravel()[left]=right%ia.shape[2]
    return link


def compare(m,other,scope,undisputed,link):
    a=m["ids"]
    b=other["ids"]
    valid=(a>=0)&scope
    peer=(b>=0)&scope
    if undisputed:
        valid &= ~m["ambiguous"]
        peer &= ~other["ambiguous"]
    common=valid & peer
    same=common & (a==b)
    raw=valid & (link>=0) & np.take_along_axis(peer,link,axis=-1)
    require(same.sum()<=raw.sum(),"同号同峰计数超过同峰总数")
    return dict(N=valid.sum(),other=peer.sum(),intersection=common.sum(),
                same_label_same_peak=same.sum(),same_label_other_peak=(common & ~same).sum(),
                main_only=(valid & ~peer).sum(),other_only=(peer & ~valid).sum(),
                same_peak=raw.sum(),same_peak_other_label=raw.sum()-same.sum(),
                main_no_corresponding_peak=valid.sum()-raw.sum(),other_no_corresponding_peak=peer.sum()-raw.sum())


def periods(mask,held):
    """以开发或留出连续时段为边界，不把边界两侧当成连续跟踪。"""
    seg=np.cumsum(np.r_[True,held[1:]!=held[:-1]])
    i=np.arange(len(mask)).reshape((len(mask),)+(1,)*(mask.ndim-1))
    prev=np.maximum.accumulate(np.where(mask,i,-1),axis=0)
    prev=np.roll(prev,1,axis=0)
    prev[0]=-1
    same=mask&(prev>=0)&(seg[prev]==seg[i])
    gap=np.where(same,i-prev-1,-1)
    return gap,prev


def tracks(m,valid,scope,held):
    gap,_=periods(valid,held)
    g=gap[scope]
    v=valid[scope]
    return dict(appearances=v.sum(),first=(v & (g<0)).sum(),adjacent=(g==0).sum(),
                returns=(g>0).sum(),absent=summary(g[g>0]),measured_labels=v.any(0).sum())


def data_check(root,out):
    start=time.perf_counter()
    seal,w,m,scopes=load_input(root)
    main=root/"分组测量/main"
    f=root/"纯黑点成果"
    replay=f/"逐点回放"
    controls=dict(initial=arrays(main/"全段对照.npz"),stepwise=arrays(main/"分步对照.npz"),primary=m)
    links={}
    for name,b in controls.items():
        checks(b,w["frames"],range(4))
        links[name]=raw_links(m,b)
    official=read(main/"同身份比较.json")["by_count"]
    coverage, disagreements={},[]
    names=list(w["cameras"])
    valid=m["ids"]>=0
    counts=valid.sum(axis=1)
    hold=w["holdout"]
    for section,part in scopes.items():
        result={}
        for mode in ("observed","undisputed"):
            clean=mode=="undisputed"
            keep=part[:,None,None]
            summary_rows={k:compare(m,b,keep,clean,links[k]) for k,b in controls.items()}
            numbers={k:row["other"] for k,row in summary_rows.items()}
            best=max(numbers.values())
            winners=[k for k,v in numbers.items() if v==best]
            n=numbers["primary"]
            record=dict(B=best,N=n,N_over_B=rate(n,best),meets95=bool(20*n>=19*best),
                        winners=winners,counts=numbers,comparison=summary_rows)
            for winner in winners:
                row=summary_rows[winner]
                row.update(retained=rate(row["intersection"],best),same_peak_retained=rate(row["same_label_same_peak"],best))
            result[mode]=record
            audit=official[section][mode]
            if numbers!=audit["counts"] or best!=audit["best"] or any(
                    summary_rows[k]["intersection"]!=audit["common"][k]["identity"] or
                    summary_rows[k]["same_label_same_peak"]!=audit["common"][k]["same_pixel"]
                    for k in winners):
                disagreements.append([section,mode,"最佳组或交集与封存值不同"])
        result["by_camera"]={}
        for j,cam in enumerate(names):
            select=part[:,None,None]&(np.arange(4)[None,:,None]==j)
            result["by_camera"][cam]={k:compare(m,b,select,False,links[k]) for k,b in controls.items()}
        coverage[section]=result
    save(out/"coverage.json",coverage)
    print("同口径",[(k,a["observed"]["N"],a["observed"]["B"]) for k,a in coverage.items()],flush=True)
    vp=project(w)
    original=project(m)
    require(np.allclose(vp,original,equal_nan=True,atol=1e-7,rtol=1e-11),"机体坐标变换未保持像素")
    error=distance(vp,w["obs"])
    stamp=check_json(replay/"评测观测.jsonl",w)
    tri,e_tri,export=check_csv(replay,w,stamp,error)
    direct=np.isfinite(tri).all(2)
    solved=w["solved"]
    dif=distance(tri,w["body"]@w["pose"][:,:,:3].transpose(0,2,1)+w["pose"][:,None,:,3])
    global_gap,_=periods(counts>0,hold)
    local_gap,_=periods(valid,hold)
    data={}
    for key,part in scopes.items():
        row=seal["coverage"][key]
        d=direct[part]
        active=valid&part[:,None,None]
        slots=part.sum()*valid.shape[1]*valid.shape[2]
        present=counts[part]
        stats=dict(frames=part.sum(),solved=solved[part].sum(),slots=slots,observations=active.sum(),
                   empty_slots=slots-active.sum(),empty_camera_frames=(valid[part].sum(2)==0).sum(),
                   no_camera=(present==0).sum(),single_camera=(present==1).sum(),
                   multi_camera=(present>=2).sum(),direct=d.sum(),direct_failed=(present>=2).sum()-d.sum(),
                   model_emitted=solved[part].sum()*valid.shape[2],
                   only_model=(solved[part,None]&~d).sum(),neither=(~solved[part,None]&~d).sum(),
                   zero_direct=(d.sum(1)==0).sum(),under_three_direct=(d.sum(1)<3).sum(),
                   observed_disputed=(active&m["ambiguous"]).sum(),all_flags=m["ambiguous"][part].sum(),
                   per_camera=active.sum((0,2)),per_view_count=np.bincount(present.ravel(),minlength=5),
                   rigid=metric(error,active),direct_reproject=metric(e_tri,active),
                   direct_model_mm=summary(1000*dif[part][d]),by_id=tracks(m,counts>0,part,hold),
                   by_camera_id=tracks(m,valid,part,hold),
                   distinct_multiview=(present>=2).any(0).sum(),
                   rigid_on_returns=metric(error,active&(global_gap[:,None]>0)),
                   routes=dict(Counter(m["route"][part])),seconds_recorded=summary(m["seconds"][part]),
                   alternatives={str(k):v for k,v in Counter(m["alternatives"][part]).items()})
        if stats["observations"]!=row["measurements"] or stats["rigid"]["within"]!=row["reprojection"]["within_one"]:
            disagreements.append([key,"有效观测或刚体残差不一致"])
        if stats["by_id"]["returns"]!=row["identity"]["recovered"]:
            disagreements.append([key,"跨缺测恢复分段口径不同",stats["by_id"]["returns"],row["identity"]["recovered"]])
        data[key]=stats
    groups={k:read(root/"分组测量"/k/"本组统计.json") for k in
            ["main"]+[prefix+str(i) for i in range(4) for prefix in ("only","except")]}
    perf=dict(detection_s=seal["detection_s"],model_s=seal["protocol"]["elapsed_seconds"],
              inference_s=seal["tracking_s"],comparison_s=seal["comparison_s"],
              group_main_s=groups["main"]["total_seconds"],evaluation_export_s=seal["evaluation_export_s"],
              stages=groups["main"]["stages"],
              other_groups_s={k:v["total_seconds"] for k,v in groups.items() if k!="main"})
    save(out/"primary.json",dict(seal=seal["sealed"],images=seal["images"],camera_names=names,parts=data,
                                   export=export,timing=perf,notes=disagreements,
                                   max_coordinate_delta_px=np.nanmax(distance(vp,original)),
                                   process=os.getpid(),elapsed_s=time.perf_counter()-start))
    with (out/"primary.npz").open("xb") as stream:
        np.savez_compressed(stream,frames=w["frames"],holdout=hold,peak=m["ids"].astype(np.int32),
                            ids=w["ids"],cameras=w["cameras"],timestamp=stamp,rigid=error,direct=e_tri,
                            direct_m=tri,model_difference_m=dif,dispute=w["ambiguous"],
                            global_gap=global_gap.astype(np.int16),local_gap=local_gap.astype(np.int16),
                            initial=controls["initial"]["ids"].astype(np.int32),
                            stepwise=controls["stepwise"]["ids"].astype(np.int32))
    table(out/"frames.csv",["帧","留段","有位姿","实测","多机","直接三维","仅模型","仅一机","零机",
        "刚体1px内","刚体最大px","实测争议","重新报出","原分支计数","路径","分组记录秒"],
        ([int(frame),int(hold[i]),int(solved[i]),valid[i].sum(),(counts[i]>=2).sum(),direct[i].sum(),
          (solved[i]&~direct[i]).sum(),(counts[i]==1).sum(),(counts[i]==0).sum(),
          (error[i]<=1).sum(),float(np.nanmax(error[i])) if valid[i].any() else "",
          int((valid[i]&m["ambiguous"][i]).sum()),int((global_gap[i]>0).sum()),
          m["alternatives"][i],m["route"][i],m["seconds"][i]] for i,frame in enumerate(w["frames"])))
    print("主组复核",data["all"]["observations"],data["all"]["direct"],disagreements,flush=True)


if __name__=="__main__":
    import sys
    data_check(Path(sys.argv[1]),Path(sys.argv[2]))
