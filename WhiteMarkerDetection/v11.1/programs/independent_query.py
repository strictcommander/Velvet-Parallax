"""在开发时段用全原图区测得的白孔和同步多视角几何直接定名。"""
from itertools import combinations,product
from collections import Counter,defaultdict
import numpy as np
import cv2
from geometry import centers, lens, triangulate


# 沿用四圆模型的实体几何条件，角度、比值都在三维空间检查。
PARALLEL_SINE=.18
ORTHOGONAL_COSINE=.20
SPAN_RATIO=1.35
SEPARATION_DIAMETERS=2.


def pairs(a,b,points,T,P,C,gate):
    # 两条反投影射线的极平面约束，在正深度和原图最小二乘交会前排除不可能的组合。
    def rays(j):
        K,d=lens(P[j])
        xy=cv2.undistortPoints(points[j][:,1:3].copy(),K,d).reshape(-1,2)
        return np.column_stack((xy,np.ones(len(xy))))
    u,v=rays(a),rays(b)
    rotation=T[b,:,:3]@T[a,:,:3].T
    E=np.cross((T[b,:,:3]@(C[a]-C[b]))[:,None],rotation,axis=0)
    line_b=u@E.T
    line_a=v@E
    residual=np.abs(line_b@v.T)
    limit=gate*(np.linalg.norm(line_b[:,:2],axis=1)[:,None]/P[b,0]+np.linalg.norm(line_a[:,:2],axis=1)[None,:]/P[a,0])
    return np.column_stack(np.nonzero(residual<=limit))


def order(q,cameras,diameter):
    # 主翼长于尾翼，两个翼展近乎平行，翼展与纵向近乎垂直。两机均须看到机体上表面。
    for a,b,c,d in ((0,1,2,3),(0,2,1,3),(0,3,1,2)):
        u,v=q[b]-q[a],q[d]-q[c]
        lu,lv=np.linalg.norm(u),np.linalg.norm(v)
        if lu<lv:
            a,b,c,d=c,d,a,b
            u,v=v,u
            lu,lv=lv,lu
        if min(lu,lv)<=0 or lu<SPAN_RATIO*lv:
            continue
        if np.linalg.norm(np.cross(u,v))>PARALLEL_SINE*lu*lv:
            continue
        main=.5*(q[a]+q[b])
        axis=main-.5*(q[c]+q[d])
        length=np.linalg.norm(axis)
        if length<SEPARATION_DIAMETERS*diameter or abs(axis@u)>ORTHOGONAL_COSINE*length*lu:
            continue
        side=(cameras-main)@np.cross(axis,u)
        if np.all(side>0):
            a,b=b,a
            u=-u
        elif not np.all(side<0):
            continue
        if v@u<0:
            c,d=d,c
        yield (a,b,c,d)


def bootstrap(points,T,P,develop,gate):
    C=centers(T)
    obs=np.full((len(points),len(C),4,2),np.nan)
    links=[]
    pixel=[]
    index={}
    stats=Counter()
    for i in np.flatnonzero(develop):
        available=[c for c,p in enumerate(points[i]) if len(p)>=4]
        for a,b in combinations(available,2):
            stats['complete_pairs']+=1
            ids=pairs(a,b,points[i],T,P,C,gate)
            if len(ids)<4:
                continue
            index[(i,a,b)]=range(len(links),len(links)+len(ids))
            for j,k in ids:
                row=np.full((len(C),2),np.nan)
                row[a]=points[i][a][j,1:3]
                row[b]=points[i][b][k,1:3]
                pixel.append(row)
                links.append((int(j),int(k)))
    if not pixel:
        raise ArithmeticError('开发段没有可交会的四孔候选')
    xyz,err=triangulate(np.asarray(pixel),T,P)
    accepted=defaultdict(set)
    for (i,a,b),span in index.items():
        choices=defaultdict(list)
        for k in span:
            if np.isfinite(xyz[k]).all() and np.all(err[k,[a,b]]<=gate):
                choices[links[k][0]].append(k)
        answers=set()
        for left in combinations(choices,4):
            for selected in product(*(choices[j] for j in left)):
                right=tuple(links[k][1] for k in selected)
                if len(set(right))!=4:
                    continue
                stats['tested']+=1
                q=xyz[list(selected)]
                diameter=[]
                for c,indices in ((a,left),(b,right)):
                    depth=q@T[c,2,:3]+T[c,2,3]
                    width=points[i][c][list(indices),3:5].max(1)
                    diameter.extend(depth*width/P[c,0])
                for ids in order(q,C[[a,b]],np.median(diameter)):
                    answers.add((tuple(left[j] for j in ids),tuple(right[j] for j in ids)))
        if len(answers)!=1:
            stats['conflict' if answers else 'incompatible']+=1
            continue
        la,lb=next(iter(answers))
        accepted[i,a].add(la)
        accepted[i,b].add(lb)
        stats['unique_pairs']+=1
    for (i,c),labels in accepted.items():
        if len(labels)!=1:
            stats['conflicting_views']+=1
            continue
        ids=next(iter(labels))
        obs[i,c]=points[i][c][list(ids),1:3]
    stats['complete_frames']=int((np.isfinite(obs[:,:,0,0]).sum(1)>=2).sum())
    if np.isfinite(obs[~develop]).any():
        raise ArithmeticError('开发段选择错误')
    return obs,dict(stats)
