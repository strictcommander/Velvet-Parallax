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
