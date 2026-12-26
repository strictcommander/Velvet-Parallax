"""独立核对多机点能否单独确定一个刚体姿态。不触碰封存求解流程。"""
from pathlib import Path
from fractions import Fraction
import os

import numpy as np
from field_io import arrays, read, rows, require, save, table


def spans(x):
    """对于存盘的二进制数，用精确有理数算叉积。返回是否有三个非共线点及证据行号。"""
    if len(x)<3:
        return None
    base=tuple(Fraction(float(v)) for v in x[0])
    edge=None
    for i in range(1,len(x)):
        vec=tuple(Fraction(float(v))-o for v,o in zip(x[i],base))
        if not any(vec):
            continue
        if edge is None:
            edge=vec
            j=i
            continue
        if any(edge[k]*vec[(k+1)%3] != vec[k]*edge[(k+1)%3] for k in range(3)):
            return (0,j,i)
    return None


def diagnostic(x):
    n=len(x)
    legacy=int(np.linalg.matrix_rank(x-x.mean(0))) if n else 0
    centered=x[1:]-x[0] if n else x
    s=np.linalg.svd(centered,compute_uv=False) if n>=2 else np.empty(0)
    dim=int(np.linalg.matrix_rank(centered)) if n>=2 else 0
    ratio=float(s[1]/s[0]) if len(s)>1 and s[0]>0 else 0.
    witness=spans(x)
    require(dim<=min(3,max(0,n-1)), "仿射维数不能超过点数减一")
    return bool(witness),legacy,dim,ratio,witness


def audit(root,out):
    world=arrays(root/"纯黑点成果/全段世界坐标.npz")
    main=arrays(root/"分组测量/main/逐帧观测.npz")
    assert_raw=world["associations"]>=0
    flags=(assert_raw.sum(1)>=2)
    tri=np.full((*flags.shape,3),np.nan)
    labels={s:i for i,s in enumerate(world["ids"])}
    first=int(world["frames"][0])
    pose_counts={}
    logged=read(root/"分组测量/main/独立分支.json")
    triggered={v["frame"] for v in logged["rows"]}
    for row in rows(root/"纯黑点成果/逐点回放/黑点位姿.csv"):
        pose_counts[int(row[0])]=int(row[6])
    for row in rows(root/"纯黑点成果/逐点回放/黑点坐标.csv"):
        if row[3]=="ok":
            tri[int(row[0])-first,labels[row[1]]]=row[4:7]
    mask=np.isfinite(tri).all(2)
    require(np.all(~mask|flags),"存在不足两机就判直接量测的点")
    info=[]
    for i,frame in enumerate(world["frames"]):
        j=np.flatnonzero(mask[i])
        require(len(j)==pose_counts[int(frame)],"坐标表与位姿表三维点计数不同")
        a=diagnostic(tri[i,j])
        b=diagnostic(world["body"][j])
        c=diagnostic(main["body"][np.flatnonzero(flags[i])])
        proof=" ".join(world["ids"][j[list(a[4])]]) if a[4] else ""
        info.append(dict(frame=int(frame),holdout=int(world["holdout"][i]),direct=len(j),
            multiple=int(flags[i].sum()),exact_xyz=int(a[0]),exact_model=int(b[0]),exact_group=int(c[0]),
            centered_xyz=a[1],centered_model=b[1],centered_group=c[1],difference_xyz=a[2],difference_model=b[2],
            s2_over_s1_xyz=a[3],s2_over_s1_model=b[3],witness=proof,triggered=int(frame in triggered),
            can_determine=int(a[0] and b[0]),pose_output=int(world["solved"][i])))
    table(out/"direct_rank.csv",info[0].keys(),[v.values() for v in info])
    result={}
    for k,subset in (("all",info),("holdout",[v for v in info if v["holdout"]]),
                     ("development",[v for v in info if not v["holdout"]])):
        weak=[v for v in subset if not v["can_determine"]]
        result[k]=dict(frames=len(subset),zero_one_two=[sum(v["direct"]==i for v in subset) for i in range(3)],
            possible=len(subset)-len(weak),weak=len(weak),actual_triggered=sum(v["triggered"] for v in subset),
            above_two_collinear=[v["frame"] for v in weak if v["direct"]>=3],
            no_independent_pose=[v["frame"] for v in weak],
            missing_checks=[v["frame"] for v in weak if not v["triggered"]],
            extra_checks=[v["frame"] for v in subset if v["triggered"] and v["can_determine"]],
            by_coordinates={kind:dict(exact=sum(v["exact_"+kind] for v in subset),
                centered=sum(v["centered_"+kind]>=2 for v in subset),
                false_positive=[v["frame"] for v in subset if v["centered_"+kind]>=2 and not v["exact_"+kind]])
                for kind in ("xyz","model","group")},
            numerical_disagreement=[v["frame"] for v in subset if
                (v["difference_model"]>=2)!=bool(v["exact_model"]) or
                (v["difference_xyz"]>=2)!=bool(v["exact_xyz"])])
    result["pid"]=os.getpid()
    save(out/"direct_rank.json",result)
    print("直接三维可观测性",result["all"],flush=True)


if __name__=="__main__":
    import sys
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
