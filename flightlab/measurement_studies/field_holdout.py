"""冻结单机原峰与其余机位的留机比较。在同号槽位直接取值，严禁按距离重新配号。"""
import os
from pathlib import Path
import time

import numpy as np
from field_io import arrays, checks, distance, load_input, metric, pixels, rate, read, require, save, summary, table
from field_compare import periods, raw_links
from field_rays import crossing, residuals


def summarize(a,scope):
    measured=a["peak"]>=0
    valid=scope&measured
    d=a["direct"]
    r=a["rigid"]
    independently_solved=np.isfinite(d)&valid
    stable=a["agrees_main"] & a["agrees_support"] & independently_solved
    clean=stable & ~a["any_dispute"]
    pair=valid & (a["link"]>=0)
    miss=pair & ~a["agrees_main"]
    coincident=a["agrees_main"]&valid
    prior=a["previous"]
    gap=a["gap"]
    transitions=pair & (gap==0)
    prev_label=np.take_along_axis(a["link"],prior,axis=0)
    compare=transitions&(prev_label>=0)
    switch=compare&(prev_label!=a["link"])
    recovery=valid&(gap>0)
    before=np.take_along_axis(d,prior,axis=0)
    both=recovery&independently_solved&np.isfinite(before)
    agree_both=both&(before<=1)&(d<=1)
    previous_match=np.take_along_axis(a["agrees_main"],prior,axis=0)
    recovered_linked=recovery&(prev_label>=0)&(a["link"]>=0)
    return dict(slots=scope.sum(),held=valid.sum(),unreported=(scope&~measured).sum(),
                no_other= (valid&(a["n_other"]==0)).sum(),one_other=(valid&(a["n_other"]==1)).sum(),
                two_or_more=(valid&(a["n_other"]>=2)).sum(),predicted_direct=metric(d,valid),
                predicted_rigid=metric(r,valid),independent_ray=metric(a["ray"],valid),
                rigid_only=metric(r,valid & ~independently_solved),
                paired_main_peak=pair.sum(),same_peak_same_label=coincident.sum(),
                same_peak_other_label=miss.sum(),peak_absent_from_main=(valid&~pair).sum(),
                same_label_different_peak=(valid&a["other_peak"]).sum(),
                direct_consistent_main=metric(d,stable),direct_undisputed=metric(d,clean),
                continuous_compare=compare.sum(),continuous_disagreement=switch.sum(),
                returns=recovery.sum(),return_direct=metric(d,recovery),return_rigid=metric(r,recovery),
                return_endpoints=both.sum(),return_both_within=agree_both.sum(),
                return_both_same_main=(both&previous_match&coincident).sum(),
                return_compare=recovered_linked.sum(),
                return_change=(recovered_linked&(prev_label!=a["link"])).sum(),
                undisputed_held=(valid&~a["any_dispute"]).sum(),
                direct_large_10=(independently_solved&(d>10)).sum(),
                rigid_large_10=(valid&np.isfinite(r)&(r>10)).sum(),
                direct_and_rigid=(independently_solved&np.isfinite(r)).sum(),
                disagreement_over_1=(independently_solved&np.isfinite(r)&((r<=1)!=(d<=1))).sum(),
                ray_delta_px=summary(a["ray_delta"][valid & np.isfinite(a["ray_delta"])]),
                ray_threshold_changes=(independently_solved & np.isfinite(a["ray"]) & ((a["ray"]<=1)!=(d<=1))).sum(),
                rigid_delta_px=summary(a["rigid_delta"][valid & np.isfinite(a["rigid_delta"])]),
                eligible_unobserved=(valid & (a["n_other"]>=2) & ~independently_solved).sum())


def run(root,out):
    start=time.perf_counter()
    seal,w,m,parts=load_input(root)
    folder=root/"纯黑点成果/独立留机"
    frozen=arrays(folder/"留机独立观测.npz")
    official=read(folder/"留机独立验证.json")
    require(np.array_equal(frozen["frames"],w["frames"]),"封存留机顺序不符")
    groups=root/"分组测量"
    slots=m["ids"].shape
    a={}
    for k in ("peak","link","n_other","gap","previous","ray_status"):
        a[k]=np.full(slots,-1,np.int32)
    for k in ("agrees_main","other_peak","agrees_support","any_dispute"):
        a[k]=np.zeros(slots,bool)
    for k in ("direct","rigid","ray","rigid_delta","ray_delta","angle"):
        a[k]=np.full(slots,np.nan)
    cases=[]
    notes=[]
    status={}
    for j,name in enumerate(w["cameras"]):
        others=[v for v in range(4) if v!=j]
        one=arrays(groups/f"only{j}"/"逐帧观测.npz")
        rest=arrays(groups/f"except{j}"/"逐帧观测.npz")
        held_solve=checks(one,w["frames"],[j])
        other_solve=checks(rest,w["frames"],others)
        for z in (one,rest):
            for k in ("P","T","body"):
                require(np.array_equal(z[k],m[k]),"不同组间开发构型或标定不一致")
        status[name]={key:dict(only=(held_solve&mask).sum(),except_cam=(other_solve&mask).sum(),
                              both=(held_solve&other_solve&mask).sum(),frames=mask.sum())
                      for key,mask in parts.items()}
        status[name]["only_failed"]=w["frames"][~held_solve]
        status[name]["except_failed"]=w["frames"][~other_solve]
        ids=one["ids"][:,j]
        hit=ids>=0
        obs=one["obs"][:,j]
        link=raw_links(one,m)[:,j]
        raw_links(rest,m)
        require(np.array_equal(frozen["ids"][:,j][hit],ids[hit])
                and np.array_equal(frozen["observed"][:,j][hit],obs[hit],equal_nan=True),
                "单机组和留机导出原峰或图像坐标不符")
        require(np.isfinite(frozen["observed"][:,j]).all(2).sum()==hit.sum(),"留机观测覆盖数不同")
        support=rest["ids"]>=0
        count=support.sum(1)
        require(np.array_equal(frozen["n_other_views"][:,j][hit],count[hit]),"其他机位支持数有差异")
        gap,prev=periods(hit,w["holdout"])
        a["gap"][:,j]=gap
        a["previous"][:,j]=prev
        a["peak"][:,j]=ids
        a["link"][:,j]=link
        a["n_other"][:,j]=count
        a["agrees_main"][:,j]=hit&(ids==m["ids"][:,j])
        a["other_peak"][:,j]=hit&(m["ids"][:,j]>=0)&(ids!=m["ids"][:,j])
        a["agrees_support"][:,j]=np.all(~support|(rest["ids"]==m["ids"]),axis=1)
        a["any_dispute"][:,j]=one["ambiguous"][:,j]|m["ambiguous"][:,j]|(
            support&(rest["ambiguous"]|m["ambiguous"])).any(1)
        direct=distance(frozen["projected_direct"][:,j],obs)
        expected_r=distance(frozen["projected_rigid"][:,j],obs)
        for pred,tag in ((direct,"direct"),(expected_r,"rigid")):
            require(np.allclose(pred[hit],frozen["error_"+tag][:,j][hit],atol=1e-9,rtol=0,equal_nan=True),
                    f"留机 {tag} 的导出误差不等于二维欧氏距离")
        pose=rest["pose"]
        structure=rest["body"] @ pose[:,:,:3].transpose(0,2,1)+pose[:,None,:,3]
        uv=pixels(structure,rest["T"][j],rest["P"][j])
        cloud,flags,angles=crossing(rest,hit,others)
        tr=pixels(cloud,rest["T"][j],rest["P"][j])
        a["rigid"][:,j]=distance(uv,obs)
        a["direct"][:,j]=direct
        a["ray"][:,j]=distance(tr,obs)
        a["ray_status"][:,j]=flags
        a["angle"][:,j]=angles
        a["rigid_delta"][:,j]=distance(uv,frozen["projected_rigid"][:,j])
        a["ray_delta"][:,j]=distance(tr,frozen["projected_direct"][:,j])
        if not np.allclose(a["rigid"][:,j][hit],expected_r[hit],atol=1e-7,rtol=0,equal_nan=True):
            notes.append([name,"独立刚体投影不同"])
        if not np.array_equal(hit&(flags==3),hit&np.isfinite(direct)):
            notes.append([name,"独立射线法与封存法可解范围不同"])
        print("完成",name,hit.sum(),np.isfinite(direct).sum(),flush=True)
    # 全部误差均按原始精度判断，原峰和标签两套分母同时保留。
    with (out/"held.npz").open("xb") as stream:
        np.savez_compressed(stream,frames=w["frames"],labels=w["ids"],cameras=w["cameras"],
                            holdout=w["holdout"],**a)
    totals={}
    for key,idx in parts.items():
        mask=np.broadcast_to(idx[:,None,None],slots)
        totals[key]={"total":summarize(a,mask)}
        for j,cam in enumerate(w["cameras"]):
            row=summarize(a,mask&(np.arange(4)[None,:,None]==j))
            totals[key][cam]=row
            s=official[key][cam]
            for k,v in (("predicted_direct","triangulation_over_all_held"),("predicted_rigid","rigid_over_all_held")):
                for ours,theirs in (("expected","expected"),("n","solved"),("within","within_one"),("over","over_one")):
                    if row[k][ours]!=s[v][theirs]:
                        notes.append([key,cam,k,ours,row[k][ours],s[v][theirs]])
            for k,v in (("paired_main_peak","associated"),("same_peak_other_label","conflict"),
                        ("continuous_compare","compared_steps"),("continuous_disagreement","discrepancies")):
                if row[k]!=s[v]:
                    notes.append([key,cam,k,row[k],s[v]])
        x=totals[key]["total"]
        print(key,[(k,x[k]["within"],x[k]["n"],x[k]["expected"]) for k in
                   ("predicted_direct","predicted_rigid","independent_ray","direct_consistent_main")],flush=True)
    # 用另外的射线交会公式检查主结果可解性与直接测量槽位。
    measured=m["ids"]>=0
    xyz,flag,angle=crossing(m,np.ones((slots[0],slots[2]),bool),range(4))
    re=residuals(m,xyz,measured)
    primary=dict(direct=(flag==3).sum(),insufficient=(flag==0).sum(),degenerate=(flag==1).sum(),
                 nonpositive=(flag==2).sum(),reprojection=metric(re,measured),
                 available_angle_deg=summary(angle[flag==3]))
    with (out/"primary_rays.npz").open("xb") as stream:
        np.savez_compressed(stream,frames=w["frames"],flags=flag,angle_deg=angle,xyz=xyz,errors=re)
    save(out/"held.json",dict(parts=totals,groups=status,reference_differences=notes,main_rays=primary,
                              process=os.getpid(),elapsed_s=time.perf_counter()-start))
    print("封存口径差异",notes[:10],len(notes))
    table(out/"held_frames.csv",["帧","机位","留段","独立单机实测","独立三维配对","直接1px内","刚体配对",
                                "刚体1px内","同峰不同号","跨缺测再现","主组与预测支持原峰全同且可交会"],
          ([int(t),cam,int(w["holdout"][i]),int((a["peak"][i,j]>=0).sum()),
            int(np.isfinite(a["direct"][i,j]).sum()),int((a["direct"][i,j]<=1).sum()),
            int(np.isfinite(a["rigid"][i,j]).sum()),int((a["rigid"][i,j]<=1).sum()),
            int(((a["link"][i,j]>=0)&~a["agrees_main"][i,j]).sum()),int((a["gap"][i,j]>0).sum()),
            int((a["agrees_main"][i,j]&a["agrees_support"][i,j]&np.isfinite(a["direct"][i,j])).sum())]
            for i,t in enumerate(w["frames"]) for j,cam in enumerate(w["cameras"])))


if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]))
