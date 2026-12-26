"""同一序列两次独立封存的后验核对。只在两个版本各自验证后使用，不将对应送回求解器。"""
import os
import time
from pathlib import Path
import numpy as np

from field_io import arrays, checks, check_json, distance, load_input, read, require, rows, save, summary, table
from field_rank import spans


def match_images(old, new):
    """峰号只在单一运行内唯一。跨版本须同时核对拍摄位置和原始像素坐标。"""
    a,b=old["ids"],new["ids"]
    x,y=old["obs"],new["obs"]
    require(a.shape==b.shape and x.shape==y.shape, "跨版测量维度不同")
    live,seen=a>=0,b>=0
    p,q=np.flatnonzero(live),np.flatnonzero(seen)
    peaks,ii,jj=np.intersect1d(a.ravel()[p],b.ravel()[q],assume_unique=True,return_indices=True)
    left,right=p[ii],q[jj]
    same_image=(left//a.shape[-1])==(right//b.shape[-1])
    same_xy=(x.reshape(-1,2)[left]==y.reshape(-1,2)[right]).all(axis=1)
    verified=same_image&same_xy
    link=np.full(a.shape,-1,dtype=np.int32)
    link.ravel()[left[verified]]=right[verified]%a.shape[-1]
    common=live&seen
    same=common&(a==b)&(x==y).all(3)
    uncertain=common&(a==b)&~same
    distinct=common&(a!=b)
    require(np.array_equal(common,same|uncertain|distinct),"跨版交集拆分不全")
    require(np.array_equal(same,link==np.arange(a.shape[-1])),"原峰核对不对称")
    return dict(old=live,new=seen,common=common,same=same,different=distinct,unknown=uncertain,
                same_xy_other_number=distinct&(x==y).all(3),
                shared_peak=(link>=0),other_label=(link>=0)&~same,
                changed_dispute=(old["ambiguous"]!=new["ambiguous"])&common),dict(
                common_numbers=len(peaks),other_image=(~same_image).sum(),
                other_xy=(same_image&~same_xy).sum(),verified=verified.sum())


def attitude(old,new):
    """用相对旋转的反对称部分和迹求主角，避免小角度时直接反余弦丢失精度。"""
    a=np.isfinite(old).all((1,2))
    b=np.isfinite(new).all((1,2))
    pair=a&b
    v,w=old[pair],new[pair]
    m=w[:,:,:3]@v[:,:,:3].transpose(0,2,1)
    skew=m-m.transpose(0,2,1)
    sine2=np.linalg.norm(skew[:,[2,0,1],[1,2,0]],axis=1)
    cosine2=np.trace(m,axis1=1,axis2=2)-1.
    angles=np.degrees(np.arctan2(sine2,cosine2))
    mm=1000*distance(w[:,:,3],v[:,:,3])
    different=np.zeros(a.shape,bool)
    different[pair]=np.any(v!=w,axis=(1,2))
    pos=np.full(len(a),np.nan)
    deg=np.full(len(a),np.nan)
    pos[pair]=mm
    deg[pair]=angles
    return dict(old=a,new=b,both=pair,changed=different,mm=pos,deg=deg)


def inspect_branches(folder,group):
    """先用解的有限性确定可检查时刻，再用对应刚体点的精确叉积判断有无足够共视。"""
    saved=read(folder/"独立分支.json")
    frames=group["frames"]
    entries={int(row["frame"]):row for row in saved["rows"]}
    require(len(entries)==len(saved["rows"])==saved["triggered"],"分支时刻或数量重复")
    valid=np.isfinite(group["pose"]).all((1,2))
    hit=group["ids"]>=0
    flags=hit.sum(1)>=2
    counts=flags.sum(1)
    needed=np.zeros_like(valid)
    used=np.isin(frames,list(entries))
    require(used.sum()==len(entries) and saved["solved"]==valid.sum(),"分支记录超出时刻或有解数不一致")
    for i,frame in enumerate(frames):
        if valid[i]:
            needed[i]=spans(group["body"][flags[i]]) is None
        if used[i]:
            row=entries[frame]
            require(row["observations"]==hit[i].sum() and row["stereo"]==counts[i],
                    "分支行的同帧观测与共视统计不符")
    return dict(actual=used,needed=needed,counts=counts,entries=entries,
                candidates=sum(len(r["candidates"]) for r in entries.values()))


def compare_group(key,paths,z,parts,result,out):
    for field in ["frames","cameras","T","P","body"]:
        require(np.array_equal(z[0][field],z[1][field]),f"{key} 不满足同坐标和同一固定编号约定 {field}")
    times=z[0]["frames"]
    masks,physical=match_images(*z)
    pose=attitude(z[0]["pose"],z[1]["pose"])
    aa,bb=[inspect_branches(path/"分组测量"/key,s) for path,s in zip(paths,z)]
    extra=bb["actual"]&~aa["actual"]
    removed=aa["actual"]&~bb["actual"]
    record=dict(peak_number_check=physical,candidates=[aa["candidates"],bb["candidates"]])
    for label,part in parts.items():
        t={name:value[part].sum() for name,value in masks.items()}
        t.update(old_pose=(part&pose["old"]).sum(),new_pose=(part&pose["new"]).sum(),
                 common_pose=(part&pose["both"]).sum(),changed_pose=(part&pose["changed"]).sum(),
                 changed_in_new_branches=(part&pose["changed"]&extra).sum(),
                 added=times[extra&part],removed=times[removed&part])
        for name,r in [("old",aa),("new",bb)]:
            t[name+"_branches"]=(part&r["actual"]).sum()
            t[name+"_required"]=(part&r["needed"]).sum()
            t[name+"_missed"]=times[part&r["needed"]&~r["actual"]]
            t[name+"_excess"]=times[part&~r["needed"]&r["actual"]]
        record[label]=t
    result[key]=record
    change=pose["changed"]|extra|removed|(~pose["both"]&(pose["old"]|pose["new"]))
    for i in np.flatnonzero(change):
        frame=times[i]
        newrow=bb["entries"].get(frame)
        out.append([key,frame,int(parts["holdout"][i]),aa["counts"][i],bb["counts"][i],
                    int(aa["actual"][i]),int(bb["actual"][i]),int(pose["changed"][i]),
                    len(newrow["candidates"]) if newrow else 0,
                    newrow["angle_change_deg"] if newrow else "",
                    newrow["original_cost"]-newrow["final_cost"] if newrow else ""])
    return masks,aa,bb


def errors(previous,current,mask):
    """缺测独立列出，门槛按照各版原精度计算，单列过线和反向过线。"""
    a=mask&np.isfinite(previous)
    b=mask&np.isfinite(current)
    joint=a&b
    delta=abs(previous[joint]-current[joint])
    return dict(both=joint.sum(),lost=(a&~b).sum(),gained=(b&~a).sum(),neither=(mask&~(a|b)).sum(),
                exact=(delta==0).sum(),changed=(delta!=0).sum(),difference=summary(delta),
                into_one=(joint&(previous>1)&(current<=1)).sum(),
                over_one=(joint&(previous<=1)&(current>1)).sum())

def frame_review(old,new,held0,held1,rank0,rank1,world,parts,match,prior,after,hcommon,out):
    time_ids=world[0]["frames"]
    poses=attitude(world[0]["pose"],world[1]["pose"])
    same=match["same"]
    ranks=[]
    for file,g in zip((rank0,rank1),(prior,after)):
        raw=list(rows(file/"direct_rank.csv"))
        require(len(time_ids)==len(raw) and np.array_equal(time_ids,[int(r[0]) for r in raw])
                and np.array_equal(g["actual"],[bool(int(r[15])) for r in raw]),
                "直接定姿复核和分支记录的逐帧对应不一致")
        ranks.append(np.array([bool(int(r[16])) for r in raw]))
    a,b=ranks
    direct=[np.isfinite(x["direct_m"]).all(2) for x in (old,new)]
    diff3=1000*distance(new["direct_m"],old["direct_m"])
    require(np.all(~hcommon|((held0["peak"]>=0)&(held0["peak"]==held1["peak"]))),"单机交集与留机观测不一致")
    pairs=np.isfinite(held1["direct"])
    actual=held1["peak"]>=0
    have=pairs.sum((1,2))
    pass1=(held1["direct"]<=1).sum((1,2))
    output={}
    frame_data=[]
    for name,part in parts.items():
        dual=part&poses["both"]
        add=part&after["actual"]&~prior["actual"]
        missing=part&~b
        common=part[:,None]&direct[0]&direct[1]
        case=dict(total=part.sum(),both=(part&a&b).sum(),old_only=(part&a&~b).sum(),
                  new_only=(part&b&~a).sum(),neither=(part&~a&~b).sum(),
                  common_measured=common.sum(),old_only_measured=(part[:,None]&direct[0]&~direct[1]).sum(),
                  new_only_measured=(part[:,None]&~direct[0]&direct[1]).sum(),
                  measured_diff_mm=summary(diff3[common]),moved_direct=(diff3[common]>0).sum(),
                  compared=dual.sum(),pose_changed=time_ids[part&poses["changed"]],
                  pose_changed_except_new=time_ids[part&poses["changed"]&~add],
                  additions=time_ids[add],weak=time_ids[missing],zero_direct=time_ids[part&~direct[1].any(1)],
                  position_mm=summary(poses["mm"][dual]),rotation_deg=summary(poses["deg"][dual]),
                  added_mm=summary(poses["mm"][add&dual]),added_deg=summary(poses["deg"][add&dual]),
                  main_rigid=errors(old["rigid"],new["rigid"],same&part[:,None,None]),
                  main_direct=errors(old["direct"],new["direct"],same&part[:,None,None]),
                  held_rigid=errors(held0["rigid"],held1["rigid"],hcommon&part[:,None,None]),
                  held_direct=errors(held0["direct"],held1["direct"],hcommon&part[:,None,None]),
                  with_single=(part&actual.any((1,2))).sum(),with_direct=(part&(have>0)).sum(),
                  with_within=(part&(pass1>0)).sum(),without_direct=time_ids[part&(have==0)],
                  no_pairs_with_reports=(part&actual.any((1,2))&(have==0)).sum())
        require(sum(case[u] for u in ("both","old_only","new_only","neither"))==part.sum(),
                "直接定姿四个区间未覆盖全段")
        output[name]=case
    for i,v in enumerate(time_ids):
        frame_data.append([v,int(parts["holdout"][i]),match["old"][i].sum(),match["new"][i].sum(),
            match["common"][i].sum(),same[i].sum(),direct[0][i].sum(),direct[1][i].sum(),
            int(a[i]),int(b[i]),int(prior["actual"][i]),int(after["actual"][i]),
            int(poses["both"][i]),int(poses["changed"][i]),poses["mm"][i],poses["deg"][i],
            actual[i].sum(),have[i],pass1[i],(actual[i]&~pairs[i]).sum(),
            (held1["rigid"][i]<=1).sum(),np.isfinite(held1["rigid"][i]).sum()])
    table(out/"逐帧跨版复核.csv",["帧号","留段","旧实测","新实测","同号","同号同峰同坐标",
        "旧直接点","新直接点","旧可直接定姿","新可直接定姿","旧触发","新触发","共同有解",
        "位姿数值变化","构型中心变化_mm","主轴旋转变化_deg","单机子组报出","可留机交会",
        "交会1px内","不能留机交会","刚体1px内","可留机刚体"],frame_data)
    return output


def evaluate(v0,v1,old_primary,old_held,old_rank,current,out):
    start=time.perf_counter()
    paths=[v0,v1]
    roots=[load_input(path) for path in paths]
    seals=[x[0] for x in roots]
    require([x["version"] for x in seals]==["v11","v11.1"],"须指定两个各自完成的独立封存")
    worlds=[x[1] for x in roots]
    base=[x[2] for x in roots]
    parts=roots[1][3]
    # 只允许坐标定义、构型、时基与划分完全相同的复测。没有对齐参数，也不重新配号。
    calibration=[read(p/"纯黑点成果/相机与坐标.json") for p in paths]
    for key in ("basis","names","clock_hz","rotation"):
        require(calibration[0][key]==calibration[1][key],f"不满足跨版比较条件 {key}")
    for key in ("holdout","frames","ids","body","P","T","cameras"):
        require(np.array_equal(worlds[0][key],worlds[1][key]),f"坐标包字段不同 {key}")
    times=[check_json(p/"纯黑点成果/逐点回放/评测观测.jsonl",w) for p,w in zip(paths,worlds)]
    require(np.array_equal(*times),"同机同帧时间不一致")
    outputs=[old_primary,current/"primary"]
    photos=[]
    for folder,source,seal,stamp in zip(outputs,base,seals,times):
        log=read(folder/"primary.json")
        x=arrays(folder/"primary.npz")
        require(log["seal"]==seal["sealed"] and np.array_equal(x["timestamp"],stamp) and
                np.array_equal(x["peak"],source["ids"]),"已评测主组与封存不一致")
        photos.append(x)
    groups={}
    changes=[]
    match,aa,bb=compare_group("main",paths,base,parts,groups,changes)
    held=[arrays(f/"held.npz") for f in [old_held,current/"held"]]
    hcommon=np.zeros_like(held[0]["peak"],dtype=bool)
    for j in range(4):
        for prefix,views in [("only",[j]),("except",[i for i in range(4) if i!=j])]:
            k=prefix+str(j)
            z=[arrays(p/"分组测量"/k/"逐帧观测.npz") for p in paths]
            for point,h,s in zip(z,held,base):
                checks(point,worlds[0]["frames"],views)
                if prefix=="only":
                    require(np.array_equal(point["ids"][:,j],h["peak"][:,j]),"单机评价目录版本不符")
                else:
                    require(np.array_equal((point["ids"]>=0).sum(1),h["n_other"][:,j]),"支持机数不同")
                for key in ("T","P","body"):
                    require(np.array_equal(point[key],s[key]),"分组坐标和主组不一致")
            gm,_,_=compare_group(k,paths,z,parts,groups,changes)
            if prefix=="only":
                hcommon[:,j]=gm["same"][:,j]
    table(out/"分支及位姿变化.csv",["组名","帧号","留段","旧共视数","新共视数","旧触发","新触发",
              "矩阵有变化","新候选数","新分支调整_deg","新分支代价减少"],changes)
    review=frame_review(*photos,*held,old_rank,current/"rank",worlds,parts,match,aa,bb,hcommon,out)
    newshots=bb["actual"]&~aa["actual"]
    print("主组新触发",worlds[0]["frames"][newshots],flush=True)
    print("主组同机同号同坐标",groups["main"]["all"]["same"],"位姿不同",review["all"]["pose_changed"],flush=True)
    save(out/"跨版复核.json",dict(versions=[s["version"] for s in seals],sealed=[s["sealed"] for s in seals],
             same_settings=seals[0]["protocol"]["settings"]==seals[1]["protocol"]["settings"],
             verified_timestamps=times[0].size,groups=groups,review=review,process=os.getpid(),
             elapsed_s=time.perf_counter()-start))


if __name__=="__main__":
    import sys
    evaluate(*(Path(x) for x in sys.argv[1:]))
