"""批量投影几何假设，保持原版候选顺序、一对一约束、位姿求解和歧义判据。"""
import itertools
import numpy as np
from associate import centers,project,single,camera,triangulate,rigid3d,cv2,map_one,observation,optimize
def hypotheses(seeds,Ps,X,T,P,C,gate):
    poses=list(seeds)
    if not poses:return
    A=np.asarray(poses)
    M=X@A[:,:,:3].transpose(0,2,1)+A[:,None,:,3]
    uv,z=project(M,T,P)
    front=((C[None]-A[:,None,:,3])@A[:,:,2,None])[...,0]<0
    keep=(z>0).all((1,2))
    seen=np.zeros((len(A),4),int)
    rows=[]
    for c,a in enumerate(Ps):
        if not len(a):continue
        d=np.linalg.norm(uv[:,:,c,None]-a[None,None,:,1:3],axis=-1)
        yes=(d<gate)&front[:,c,None,None]
        keep&=(yes.sum(1)<=1).all(1)&(yes.sum(2)<=1).all(1)
        seen+=yes.sum(2)
        rows.append((c,yes))
    keep&=(seen.sum(1)>=4)&((seen>0).sum(1)>=3)
    for j in np.flatnonzero(keep):
        key=tuple((c,int(k),int(l)) for c,yes in rows for k,l in zip(*np.where(yes[j])))
        yield key,poses[j]
def triple(Ps,X,T,P,epi,span):
    # 不依赖单机看全四点。遍历跨机配对，先用对极几何与真实空间边长约束排除不可能对应。
    uv=[];keys=[]
    rays=[]
    for cam,a in enumerate(Ps):
        if len(a):
            K,d=camera(P[cam])
            q=cv2.undistortPoints(a[:,1:3].copy(),K,d).reshape(-1,2)
            rays.append(np.column_stack([q,np.ones(len(q))]))
        else:rays.append([])
    C=centers(T)
    for a,b in itertools.combinations(range(4),2):
        R=T[b,:,:3]@T[a,:,:3].T
        E=np.cross((T[b,:,:3]@(C[a]-C[b]))[:,None],R,axis=0)
        for j,k in itertools.product(range(len(Ps[a])),range(len(Ps[b]))):
            u,v=rays[a][j],rays[b][k]
            l,r=E@u,E.T@v
            bound=epi*(np.linalg.norm(l[:2])/P[b,0]+np.linalg.norm(r[:2])/P[a,0])
            if abs(v@l)>bound:continue
            row=np.full((4,2),np.nan)
            row[a]=Ps[a][j,1:3]
            row[b]=Ps[b][k,1:3]
            uv.append(row)
            keys.append({(a,j),(b,k)})
    if len(uv)<3:return
    xyz,e=triangulate(np.array(uv),T,P)
    active=np.flatnonzero((np.isfinite(xyz[:,0]))&(np.max(np.where(np.isnan(e),0,e),axis=1)<epi))
    dist=np.linalg.norm(X[:,None]-X,axis=2)
    # 先用有序边长数组排除不成立的三角形。保留原遍历的每个排列及先后次序。
    ids=np.array([p for p in itertools.combinations(active,3) if len(set.union(*(keys[j] for j in p)))==6],dtype=np.int64)
    if not len(ids):return
    tri=xyz[ids]
    widths=np.linalg.norm(tri[:,[0,0,1]]-tri[:,[1,2,2]],axis=-1)
    perms=np.array(list(itertools.permutations(range(4),3)))
    spans=dist[perms[:,[0,0,1]],perms[:,[1,2,2]]]
    ix,jx=np.nonzero(np.max(np.abs(widths[:,None]-spans),axis=-1)<=span)
    for i,j in zip(ix,jx):
        yield rigid3d(X[perms[j]],tri[i])
def assign(Ps,X,T,P,gate,solver=optimize,*,single_seeds=None):
    C=centers(T)
    proposals={}
    tested=set()
    def add(seeds):
        for key,A in hypotheses(seeds,Ps,X,T,P,C,gate):
            if key in tested:continue
            tested.add(key)
            x=observation(key,Ps)
            fit=solver(X,x,T,P,A)
            if fit is None:continue
            pose,e,sens=fit
            if e.max()>gate or map_one(pose,Ps,X,T,P,C,gate)!=key:continue
            proposals[key]=(pose,e,sens)
    add(single(Ps,X,T,P) if single_seeds is None else single_seeds)
    if not proposals or max(map(len,proposals))<6:add(triple(Ps,X,T,P,2.,.015))
    if not proposals:return None
    best=max(map(len,proposals))
    winners=[k for k in proposals if len(k)==best]
    if len(winners)!=1:return None
    key=winners[0]
    return (key,*proposals[key])
