"""给正向、反向和主方案一致性分别设置固定分母，完整保留不可比项。"""
import os
from pathlib import Path
from collections import Counter
import time

import numpy as np
import cv2

from field_io import arrays, distance, load_input, metric, pixels, rate, read, require, save, summary, table, rows
from field_compare import periods
from field_rays import crossing


def gaps(v,part,held):
    gap,_=periods(v,held)
    # 连续段内的第一次缺测计一次缺口。段末截断时不假定能找回，也不假定永久消失。
    connected=np.r_[held[1:]==held[:-1],False].reshape((len(held),)+(1,)*(v.ndim-1))
    start=v & connected & ~np.roll(v,-1,axis=0)
    n=int(start[part].sum())
    back=int((gap[part]>0).sum())
    require(n>=back,"返回次数多于连续段内的缺口")
    return dict(gaps=n,returns=back,censored=n-back,first=int((v[part]&(gap[part]<0)).sum()))


def details(indices,a,b,w,inside,projectable,support,ambiguity):
    mask=np.broadcast_to(indices,a["peak"].shape)
    m=(b["peak"]>=0)&mask
    one=(a["peak"]>=0)&mask
    rev=inside&mask
    match=one & a["agrees_main"]
    mult=match&(support>=2)
    agreed=mult&a["agrees_support"]
    pair=agreed&np.isfinite(a["direct"])
    clean=pair&~a["any_dispute"]
    official=(a["direct"]<=1)
    independent=(a["ray"]<=1)
    good=clean&official&independent
    total=int(m.sum())
    stages={
        "main":total, "same_raw_id_label":match.sum(), "multi_other":mult.sum(),
        "all_sources_match":agreed.sum(), "direct":pair.sum(),
        "undisputed":clean.sum(), "within_one":(clean&official).sum(),
        "within_one_both":good.sum(), "fraction_main":rate(good.sum(),total),
        "fraction_one":rate(good.sum(),one.sum())}
    q=one&np.isfinite(a["ray"])
    p=one&np.isfinite(a["direct"])
    return dict(funnel=stages,raw=one.sum(),frame_cameras=mask.any(2).sum(),
        has_one=one.any(2).sum(),has_except=(mask&(support>0)).any(2).sum(),
        empty_both=(mask.any(2)&~one.any(2)&~(mask&(support>0)).any(2)).sum(),
        eligible=(mask&(support>=2)).sum(),nonprojectable=(mask&(support>=2)&~projectable).sum(),
        in_frame=rev.sum(),out_of_frame=(mask&projectable&~inside).sum(),
        reverse_without_one=(rev&~one).sum(),reverse_with_one=(rev&one).sum(),
        reverse_within_one=(rev&one&independent).sum(),reverse_disputed=(rev&ambiguity).sum(),
        official_only=(p&~q).sum(),ray_only=(q&~p).sum(),both=(p&q).sum(),neither=(one&~q&~p).sum(),
        both_within=(p&q&official&independent).sum(),official_pass_ray_fail=(p&q&official&~independent).sum(),
        ray_pass_official_fail=(p&q&~official&independent).sum(),
        conditional_on_main=metric(a["direct"],match),
        stable_by_label=(good.any(1)).sum(),stable_times=good.any((1,2)).sum(),
        stable_labels=good.any((0,1)).sum())


def temporal(root,primary,parts,declared):
    """匿名链不是人工身份。只核对已封存的疑点两端在主结果的落点和分段。"""
    freq={k:Counter() for k in parts}
    mismatches=[]
    original=primary["peak"]
    for i,row in enumerate(rows(root/"分组测量/main/时间身份待核.csv")):
        t,u,c=map(int,row[:3])
        t-=int(primary["frames"][0])
        u-=int(primary["frames"][0])
        first,second,x,y=map(int,row[4:8])
        require(0<=t<u<len(primary["frames"]) and primary["holdout"][t]==primary["holdout"][u],
                "待核链接跨段或越界")
        if x>=0 and original[t,c,x]!=first or y>=0 and original[u,c,y]!=second:
            mismatches.append(i)
        for key,part in parts.items():
            if part[t]:
                tab=freq[key]
                tab["audit_rows"]+=1
                tab["both_labeled"]+=int(x>=0 and y>=0)
                tab["both_different"]+=int(x>=0 and y>=0 and x!=y)
                tab["file_disagrees"]+=int(row[8]=="True")
                tab["return_aba"]+=int(row[20]=="True")
    return dict(counts=freq,endpoint_conflicts=mismatches,
                from_summary={k:declared[k]["differing"] for k in parts})


def conditioned(root,w,out):
    """每个可见点使用两行透视投影导数，独立核验固定机位、身份和构型时的六维局部可观测性。"""
    valid=w["associations"]>=0
    t0=w["pose"][:,:,3]
    offset=w["body"]@w["pose"][:,:,:3].transpose(0,2,1)
    world=offset+t0[:,None,:]
    frames=[]
    for i in range(len(t0)):
        parts=[]
        for j in range(4):
            mask=valid[i,j]
            if not mask.any():
                continue
            p=w["P"][j]
            K=np.array([[p[0],0,p[2]],[0,p[1],p[3]],[0,0,1.]])
            a=w["T"][j]
            _,J=cv2.projectPoints(world[i,mask],cv2.Rodrigues(a[:,:3])[0],a[:,3],K,p[4:])
            deriv=J[:,3:6]@a[:,:3]
            rotation=np.cross(np.repeat(offset[i,mask],2,axis=0),deriv)
            parts.append(np.column_stack([deriv,rotation]))
        jac=np.vstack(parts) if parts else np.empty((0,6))
        rank=int(np.linalg.matrix_rank(jac)) if len(jac) else 0
        pos=ang=None
        if rank==6:
            _,s,vt=np.linalg.svd(jac,full_matrices=False)
            cov=(vt.T/s**2)@vt
            pos=float(np.sqrt(np.linalg.eigvalsh(cov[:3,:3])[-1])*1000)
            ang=float(np.degrees(np.sqrt(np.linalg.eigvalsh(cov[3:,3:])[-1])))
        frames.append([int(w["frames"][i]),int(w["holdout"][i]),rank,pos,ang])
    table(out/"rank.csv",["帧","留段","局部秩","位置最弱向标准差_mm","姿态最弱向标准差_deg"],frames)
    src=read(root/"分组测量/main/独立分支.json")
    review=[]
    for row in src["rows"]:
        for c in row["candidates"]:
            review.append([row["frame"],row["stereo"],row["observations"],row["angle_change_deg"],
                           c["source"],c["status"],c.get("angle_to_best_deg"),c.get("cost_gap")])
    table(out/"branches.csv",["帧","多机点","观测","调整转角_deg","来源","状态","与最优姿态角差_deg","代价差"],review)
    good=[s for s in review if s[-2] is not None and s[-1] is not None]
    valid_frames=[v for v in frames if v[2]==6]
    return dict(full_rank=len(valid_frames),failed=[v[0] for v in frames if v[2]!=6],
                position_mm=summary([v[3] for v in valid_frames]),angle_deg=summary([v[4] for v in valid_frames]),
                max_position=max(valid_frames,key=lambda v:v[3]),max_angle=max(valid_frames,key=lambda v:v[4]),
                branch_triggered=len(src["rows"]),branch_evaluations=len(review),
                max_candidate=max(good,key=lambda v:v[-2]),max_adjustment=max(good,key=lambda v:v[3]))


def report(root,primary,held,out):
    t=time.perf_counter()
    _,w,m,parts=load_input(root)
    a=arrays(held/"held.npz")
    b=arrays(primary/"primary.npz")
    r=arrays(held/"primary_rays.npz")
    require(np.array_equal(a["frames"],b["frames"]) and np.array_equal(b["peak"],m["ids"]),
            "冻结组不匹配")
    main=(b["peak"]>=0)
    measured=main.sum(1)
    primary_direct=np.isfinite(b["direct_m"]).all(2)
    independent=r["flags"]==3
    # 独立射线交会保留求解组坐标，坐标表是场地坐标。先验证四个外参，再统一世界系。
    change=read(root/"纯黑点成果/相机与坐标.json")["basis"]["external_from_world"]
    change=np.array(change,dtype=float)
    require(change.shape==(4,4) and np.allclose(change[3],[0,0,0,1]) and
            np.allclose(change[:3,:3].T@change[:3,:3],np.eye(3),atol=1e-10,rtol=0)
            and np.linalg.det(change[:3,:3])>0,"世界到原坐标的变换不是刚体变换")
    cam_difference=float(np.max(abs(m["T"]@change-w["T"])))
    require(cam_difference<1e-9,"四机外参不满足封存换基关系")
    ray_world=(r["xyz"]-change[:3,3])@change[:3,:3]
    fresh,code,_=crossing(dict(m,T=w["T"],P=w["P"]),np.ones_like(primary_direct),range(4))
    require(np.array_equal(code,r["flags"]) and np.allclose(fresh,ray_world,
            equal_nan=True,rtol=0,atol=1e-9),"世界系独立重算与原坐标变换不一致")
    world_difference=float(np.nanmax(distance(fresh,ray_world)))
    diff=distance(b["direct_m"],fresh)
    compare=primary_direct&independent
    mm=summary(diff[compare]*1000)
    use=np.zeros_like(main)
    eligible=np.zeros_like(main)
    trouble=np.zeros_like(main)
    error=np.full_like(a["direct"],np.nan)
    projected=np.full((*a["peak"].shape,2),np.nan)
    for j in range(4):
        rest=arrays(root/f"分组测量/except{j}/逐帧观测.npz")
        views=[i for i in range(4) if i!=j]
        count=(rest["ids"]>=0).sum(1)
        require(np.array_equal(count,a["n_other"][:,j]),"支持台数不一致")
        cloud,flag,_=crossing(rest,count>=2,views)
        uv=pixels(cloud,rest["T"][j],rest["P"][j])
        projected[:,j]=uv
        finite=np.isfinite(uv).all(2)
        use[:,j]=finite&(uv[...,0]>=-.5)&(uv[...,0]<4095.5)&(uv[...,1]>=-.5)&(uv[...,1]<2999.5)
        eligible[:,j]=finite
        trouble[:,j]=(rest["ambiguous"]&(rest["ids"]>=0)).any(1)
        one=arrays(root/f"分组测量/only{j}/逐帧观测.npz")
        error[:,j]=distance(uv,one["obs"][:,j])
    require(np.allclose(error,a["ray"],equal_nan=True,atol=1e-7,rtol=0),"同一交会在反向核验中发生改变")
    hold=w["holdout"]
    links=read(root/"分组测量/main/disputes.json")
    global_gap,previous=periods(measured>0,hold)
    crossing_heard=(a["peak"]>=0)&a["agrees_main"]&a["agrees_support"]&~a["any_dispute"]
    supported=crossing_heard&(a["direct"]<=1)&(a["ray"]<=1)
    global_ok=supported.any(axis=1)
    witnessed=crossing_heard&np.isfinite(a["ray"])&np.isfinite(a["direct"])
    global_valid=witnessed.any(axis=1)
    output={}
    timing=(b["timestamp"]-b["timestamp"][0]).astype(np.int64)
    links_review=temporal(root,b,parts,links)
    for name,part in parts.items():
        select=part[:,None,None]
        rec=part[:,None]&(global_gap>0)
        rec_ok=rec&global_ok
        prior_ok=np.take_along_axis(global_ok,previous,axis=0)
        prior_eval=np.take_along_axis(global_valid,previous,axis=0)
        both=rec&global_valid&prior_eval
        per=dict(total=details(select,a,b,w,use,eligible,a["n_other"],trouble))
        for j,cam in enumerate(w["cameras"]):
            per[cam]=details(select & (np.arange(4)[None,:,None]==j),a,b,w,use,eligible,a["n_other"],trouble)
        adjacent=links[name]
        rec_summary=gaps(measured>0,part,hold)
        rec_summary.update(return_valid=(rec&global_valid).sum(),return_supported=rec_ok.sum(),
                           both_valid=both.sum(),both_supported=(rec_ok&prior_ok).sum())
        raw_prior=select&(b["stepwise"]>=0)&main&(b["initial"]>=0)
        stable=raw_prior&(b["stepwise"]==b["peak"])&(b["initial"]==b["peak"])
        frame=part[:,None]&primary_direct
        per.update(relative_clock_spread_ns=summary(np.ptp(timing[part],axis=1)),global_recovery=rec_summary,local_recovery=gaps(main,part,hold),
                   one_recovery=gaps(a["peak"]>=0,part,hold),
                   three_methods_common=raw_prior.sum(),three_methods_same_peak=stable.sum(),
                   temporal_links=adjacent["labeled"],temporal_disagrees=adjacent["differing"],
                   main_all_three_evidence=(stable&supported).sum(),
                   primary_direct_confirmed=frame.sum(),primary_direct_covered=(frame&global_valid).sum(),
                   primary_direct_supported=(frame&global_ok).sum(),
                   multi_without_direct=(part[:,None]&(measured>=2)&~primary_direct).sum(),
                   support_by_frame=summary(global_ok.sum(1)[part]),stable_with_all_methods=metric(b["rigid"],stable),
                   blind_within=metric(a["direct"],select&(a["peak"]>=0)),
                   nonparallel_triangulations=compare[part].sum(),primary_missing=(part[:,None]&~primary_direct).sum())
        output[name]=per
    # 输出最不一致的例子与全部逐点判定，任何冲突均不改写。
    with (out/"reverse.npz").open("xb") as stream:
        np.savez_compressed(stream,frames=w["frames"],camera_names=w["cameras"],labels=w["ids"],
            predicted_xy=projected,in_image=use,has_positive_depth=eligible,reference_ambiguous=trouble,
            supported=supported,eligible=witnessed,global_gap=global_gap.astype(np.int16))
    for label,delta in (("direct",a["direct"]),("rigid",a["rigid"])):
        order=np.flatnonzero(np.isfinite(delta)&(delta>1))
        order=order[np.argsort(delta.ravel()[order])[::-1]]
        table(out/(label+"_over1.csv"),["帧号","留段","机位","编号","单机原峰","主组原峰","在主组的编号",
                "支持机数","差值_px","独立射线差值_px","有争议","所有支持机与主组同峰"],
              ([int(w["frames"][i]),int(hold[i]),w["cameras"][j],w["ids"][k],a["peak"][i,j,k],
                b["peak"][i,j,k],w["ids"][a["link"][i,j,k]] if a["link"][i,j,k]>=0 else "",
                a["n_other"][i,j,k],delta[i,j,k],a["ray"][i,j,k] if np.isfinite(a["ray"][i,j,k]) else "",
                int(a["any_dispute"][i,j,k]),int(a["agrees_support"][i,j,k])]
               for i,j,k in zip(*np.unravel_index(order,delta.shape))))
    table(out/"conflicts.csv",["帧号","留段","机位","单机编号","原峰号","主方案同峰的编号","主方案同号的原峰","时段内空帧"],
          ([int(w["frames"][i]),int(hold[i]),w["cameras"][j],w["ids"][k],a["peak"][i,j,k],
            w["ids"][a["link"][i,j,k]] if a["link"][i,j,k]>=0 else "",b["peak"][i,j,k],a["gap"][i,j,k]]
           for i,j,k in zip(*np.where(((a["link"]>=0)&~a["agrees_main"])|a["other_peak"]))))
    save(out/"evidence.json",dict(parts=output,direct_difference_mm=mm,max_camera_delta=cam_difference,max_world_delta_m=world_difference,temporal=links_review,conditioned=conditioned(root,w,out),
         direct_only=(primary_direct&~independent).sum(),ray_only=(independent&~primary_direct).sum(),
         process=os.getpid(),elapsed_s=time.perf_counter()-t))
    for name,c in output.items():
        print(name,c["total"]["funnel"],c["global_recovery"])


if __name__=="__main__":
    import sys
    report(*(Path(p) for p in sys.argv[1:]))
