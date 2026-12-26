"""逐时刻联合匹配四点。身份由刚体几何、上表面方向和多视角同时决定。"""
from body import *
from time import perf_counter
from collections import Counter
def single(Ps,X,T,P):
    for c,a in enumerate(Ps):
        for ids in itertools.combinations(range(len(a)),4):
            pts=a[list(ids),1:3]
            hull=cv2.convexHull(pts.astype('f'),clockwise=False,returnPoints=False)
            if len(hull)!=4:continue
            ring=pts[hull.ravel()]
            # 左主、右主、右尾、左尾按图像顺时针排列，镜像排列不成立。
            for shift in range(4):
                w=np.roll(ring,shift,axis=0)[[0,1,3,2]].copy()
                yield from pnp(X,w,T[c],P[c])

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
    for ids in itertools.combinations(active,3):
        if len(set.union(*(keys[i] for i in ids)))<6:continue
        y=xyz[list(ids)]
        ds=np.linalg.norm(y[:,None]-y,axis=2)
        for p in itertools.permutations(range(4),3):
            if np.max(abs(dist[np.ix_(p,p)]-ds))<=span:
                yield rigid3d(X[list(p)],y)

def map_one(A,Ps,X,T,P,C,gate):
    pred,depth=project(rigid(X,A),T,P)
    if (depth<=0).any():return None
    front=(C-A[:,3])@A[:,2]<0
    match=[]
    for c,a in enumerate(Ps):
        if not front[c] or not len(a):continue
        d=np.linalg.norm(pred[:,c,None]-a[None,:,1:3],axis=-1)
        i,j=np.nonzero(d<gate)
        # 同一候选和同一身份都必须满足一对一条件。
        if len(np.unique(i))<len(i) or len(np.unique(j))<len(j):return None
        match.extend((c,int(k),int(l)) for k,l in zip(i,j))
    if len(match)<4 or len(set(p[1] for p in match))<3:return None
    return tuple(match)

def observation(match,Ps):
    x=np.full((4,4,2),np.nan)
    for c,k,l in match:x[c,k]=Ps[c][l,1:3]
    return x

def assign(Ps,X,T,P,gate):
    C=centers(T)
    proposals={}
    tested=set()
    def add(seeds):
        for A in seeds:
            key=map_one(A,Ps,X,T,P,C,gate)
            if key is None or key in tested:continue
            tested.add(key)
            x=observation(key,Ps)
            fit=optimize(X,x,T,P,A)
            if fit is None:continue
            pose,e,sens=fit
            if e.max()>gate:continue
            k2=map_one(pose,Ps,X,T,P,C,gate)
            if k2!=key:continue
            proposals[key]=(pose,e,sens)
    add(single(Ps,X,T,P))
    if not proposals or max(map(len,proposals))<6:
        add(triple(Ps,X,T,P,2.,.015))
    if not proposals:return None
    best=max(map(len,proposals))
    winners=[k for k in proposals if len(k)==best]
    if len(winners)!=1:return None
    key=winners[0]
    return (key,*proposals[key])
