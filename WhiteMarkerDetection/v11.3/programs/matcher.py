"""相机子集单独建立物理身份。标定和验证在时间段边界断开轨迹。"""
from collections import Counter
from itertools import groupby
from time import perf_counter
import numpy as np
from tracks import AIR,FRAMES,FOUR,validation_frames
from fast_assign import assign
from associate import observation
from temporal import assign_paths,solve_observations
from live_optics import paired_center
from geometry import project,triangulate
from reconstruction import save


GATE=14.
EMPTY=np.empty((0,8),float)


def initial_assignment(task):
    i,ps,body,T,P=task
    result=assign(ps,body,T,P,GATE) if sum(map(len,ps))>=4 else None
    if result is None:
        return i,None
    match,pose,_,_=result
    return i,(observation(match,ps),pose)


def assignment(pool,points,body,T,P,limit,active,cameras,held=validation_frames()):
    views=[[row[c] if c in cameras else EMPTY for c in range(len(AIR))] for row in points]
    obs=np.full((len(points),len(AIR),len(FOUR),2),np.nan)
    poses=np.full((len(points),3,4),np.nan)
    ids=np.flatnonzero(active)
    tasks=((i,views[i],body,T,P) for i in ids)
    for i,result in pool.map(initial_assignment,tasks,chunksize=4):
        if result is not None:
            obs[i],poses[i]=result
    first=int(np.isfinite(obs[...,0]).sum())
    changed=0
    events=Counter()
    # 连续性不能传入另一段的开发或留出数据；无锚点的轨迹保留未定状态。
    for (_,use),group in groupby(range(len(points)),key=lambda i:(held[i],active[i])):
        if not use:
            continue
        span=list(group)
        lo,hi=span[0],span[-1]+1
        linked,count=assign_paths(views[lo:hi],obs[lo:hi],limit)
        changed+=int(np.any(np.isfinite(linked)!=np.isfinite(obs[lo:hi]),axis=(1,2,3)).sum())
        obs[lo:hi]=linked
        events.update(count)
    if np.any(np.isfinite(obs[~active])):
        raise ArithmeticError('跨区间关联')
    return obs,poses,dict(first_pass=first,events=dict(events),changed=changed,measured=int(np.isfinite(obs[...,0]).sum()))


class Photometry:
    """在同一轮中，每个相机、帧、候选像点只拟合一次，拟合不接收任何其他相机信息。"""
    def __init__(self,points):
        self.points=points
        self.centers={}

    def refine(self,pool,obs):
        keys=[]
        requests={}
        for i,c,m in np.argwhere(np.isfinite(obs[...,0])):
            ps=self.points[i][c]
            k,=np.flatnonzero((ps[:,1:3]==obs[i,c,m]).all(axis=1))
            key=int(FRAMES[i]),int(c),int(k)
            keys.append((i,c,m,key))
            if key not in self.centers:
                requests[key]=(*key,ps[k])
        for record in pool.map(paired_center,requests.values(),chunksize=12):
            f,c,k,point=record[:4]
            key=(f,c,k)
            if key not in requests or key in self.centers or not np.isfinite(point).all():
                raise ArithmeticError('独立光度测量异常')
            self.centers[key]=point
        result=np.full_like(obs,np.nan)
        for i,c,m,key in keys:
            result[i,c,m]=self.centers[key]
        if not np.array_equal(np.isfinite(obs),np.isfinite(result)):
            raise ArithmeticError('光度拟合改变了有效点集合')
        return result


def solve_frame(item):
    i,body,obs,T,P,seed=item
    return i,solve_observations(body,obs,T,P,seed,GATE)


def fit_poses(pool,body,obs,T,P,seeds):
    poses=np.full_like(seeds,np.nan)
    sigma=np.full((len(obs),6),np.nan)
    jobs=((i,body,x,T,P,seeds[i]) for i,x in enumerate(obs) if np.isfinite(x[...,0]).sum()>=4)
    for i,fit in pool.map(solve_frame,jobs,chunksize=4):
        if fit is not None:
            poses[i],sigma[i]=fit
    return poses,sigma


def strict_check(out,pool,points,photo,body,T,P,limit,held=validation_frames()):
    # 先用仅目标相机的数据定身份，再把它完全从其余相机求解中拿掉。只比较留出时段。
    start=perf_counter()
    n,c,k=len(FRAMES),len(AIR),len(FOUR)
    observed=np.full((n,c,k,2),np.nan)
    others=np.full((n,c,c,k,2),np.nan)
    predicted=np.full_like(observed,np.nan)
    counts=np.zeros((n,c,k),np.int16)
    states=np.full((n,c,k),1,np.int8)
    states[~held]=0
    reports=[]
    for j in range(c):
        only,_,single_report=assignment(pool,points,body,T,P,limit,held,{j},held)
        exc,_,multiple_report=assignment(pool,points,body,T,P,limit,held,set(range(c))-{j},held)
        if np.isfinite(exc[:,j]).any() or np.isfinite(np.delete(only,j,axis=1)).any():
            raise ArithmeticError('留机测量访问了错误的相机')
        observed[:,j]=photo.refine(pool,only)[:,j]
        others[:,j]=photo.refine(pool,exc)
        xy=others[:,j].transpose(0,2,1,3)
        counts[:,j]=np.isfinite(xy[...,0]).sum(2)
        have=np.isfinite(observed[:,j,:,0])
        enough=counts[:,j]>=2
        xyz,_=triangulate(xy,T,P)
        uv,z=project(xyz,T,P)
        good=enough&np.isfinite(xyz[...,0])&(z[:,:,j]>0)
        predicted[:,j][good]=uv[:,:,j][good]
        states[:,j][have]=2
        states[:,j][have&enough]=3
        states[:,j][have&good]=4
        reports.append(dict(camera=AIR[j],single=single_report,others=multiple_report,compared=int((have&good).sum())))
    err=np.linalg.norm(predicted-observed,axis=-1)
    if not np.array_equal(np.isfinite(err),states==4):
        raise ArithmeticError('留机验证数量异常')
    labels=['开发段不参与独立评分','单机未独立定名','其余相机不足双机同名点','交会或投影不可观测','独立对照']
    with (out/'strict_view.npz').open('xb') as fp:
        np.savez(fp,frames=FRAMES,cameras=AIR,identities=FOUR,held=held,observed=observed,others=others,
                 n_other_views=counts,projected_direct=predicted,error_direct=err,state=states,state_labels=np.array(labels))
    values=err[states==4]
    score=dict(n=len(values))
    if len(values):
        score.update(mean=float(values.mean()),median=float(np.median(values)),p95=float(np.percentile(values,95)),
                     maximum=float(values.max()),within1=int((values<=1).sum()))
    report=dict(seconds=perf_counter()-start,details=reports,counts={label:int((states==j).sum()) for j,label in enumerate(labels)},
                score=score,note='仅评估留出段；单机独立定名且其余机至少双目独立可见。网络权重曾关联同批原图，非外部盲拍验证。')
    save(out/'strict_view.json',report)
    return report
