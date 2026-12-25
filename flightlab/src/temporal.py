"""同一物理点的连续观测图。每条边都代表两张原图的实测，空帧无节点。"""
from associate import *
def motion_support():
    ref=legacy()
    ref[validation_frames()]=np.nan
    v=np.linalg.norm(np.diff(ref,axis=0),axis=-1)
    return float(np.nanmax(v))
def assign_paths(candidates,anchors,limit):
    # 任一端存在多个运动范围内的候选时不建立相邻边。一个连通分量只可继承一个物理身份。
    out=anchors.copy()
    count=Counter()
    run=[]
    for c in range(4):
        prev=None
        for i,frame in enumerate(candidates):
            pts=frame[c][:,1:3]
            extend={}
            if prev is not None:
                ok=np.linalg.norm(prev[:,None]-pts,axis=2)<=limit
                rows,cols=np.where(ok&(ok.sum(1,keepdims=True)==1)&(ok.sum(0,keepdims=True)==1))
                extend={int(k):prior[j] for j,k in zip(rows,cols)}
            current=[]
            for k,p in enumerate(pts):
                labels=np.flatnonzero((anchors[i,c]==p).all(1))
                if len(labels)>1:raise ValueError('同一观测重复分配')
                j=extend.get(k)
                if j is None:
                    j=len(run)
                    run.append(dict(chain=[],ids=set()))
                r=run[j]
                r['chain'].append((i,c,k))
                r['ids'].update(labels.tolist())
                current.append(j)
            prev,prior=pts,current
    proposed={}
    for r in run:
        keys=r['ids']
        if len(keys)!=1:
            count['conflicting_track' if keys else 'unlabelled_track']+=1
            count['conflicts' if keys else 'unlabelled']+=len(r['chain'])
            continue
        m,=keys
        count['labelled_track']+=1
        for i,c,k in r['chain']:
            proposed.setdefault((i,c,m),[]).append(k)
    for (i,c,m),ks in proposed.items():
        if len(ks)!=1:
            count['nonunique']+=1
            continue
        if np.isfinite(out[i,c,m]).all():continue
        out[i,c,m]=candidates[i][c][ks[0],1:3]
        count['linked']+=1
    return out,dict(count)

def seeds(X,x,T,P):
    # 仅用当前时刻实测点。可行解由正深度、图案上表面朝向和重投影误差共同判定。
    for c in range(4):
        ok=np.isfinite(x[c,:,0])
        if ok.sum()>=3:
            yield from pnp(X[ok],x[c,ok],T[c],P[c])
    if (np.isfinite(x[...,0]).sum(0)>=2).sum()>=3:
        raw,e=triangulate(x.transpose(1,0,2),T,P)
        good=np.isfinite(raw[:,0])
        if good.sum()>=3:yield rigid3d(X[good],raw[good])
def solve_observations(X,x,T,P,init,gate):
    ok=np.isfinite(x[...,0])
    if ok.sum()<4 or ok.any(0).sum()<3:return None
    C=centers(T)[ok.any(1)]
    estimates=[]
    for guess in ([init] if np.isfinite(init).all() else seeds(X,x,T,P)):
        r=optimize(X,x,T,P,guess)
        if r is None:continue
        A,e,sens=r
        if e.max()<=gate and np.all((C-A[:,3])@A[:,2]<0):
            estimates.append((np.dot(e,e),A,sens))
    if not estimates:return None
    estimates.sort(key=lambda s:s[0])
    winner=estimates[0]
    # 相同几何证据如果可由不同物理解同等解释，禁止任选姿态。
    for alt in estimates[1:]:
        if alt[0]-winner[0]<1.e-6 and np.linalg.norm(alt[1]-winner[1])>1.e-4:return None
    return winner[1:]
def finish(candidates,anchors,poses,sensitivity,X,T,P,gate):
    limit=motion_support()
    obs,meta=assign_paths(candidates,anchors,limit)
    meta['motion_px']=limit
    A=poses.copy();S=sensitivity.copy()
    changed=np.flatnonzero((np.isfinite(obs)!=np.isfinite(anchors)).any((1,2,3)))
    for i in changed:
        sol=solve_observations(X,obs[i],T,P,poses[i],gate)
        if sol is not None:A[i],S[i]=sol
        else:A[i]=np.nan;S[i]=np.nan
    meta.update(reassigned_frames=len(changed),initial_poses=int(np.isfinite(poses[:,0,0]).sum()),final_poses=int(np.isfinite(A[:,0,0]).sum()),
                rejected_poses=int(np.sum(np.isfinite(poses[:,0,0])&~np.isfinite(A[:,0,0]))))
    return obs,A,S,meta
