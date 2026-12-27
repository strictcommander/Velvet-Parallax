"""单机原图的黑底白圆相容性证据。只检查单张原图中的白圆和外板形状，不假定机翼数、孔间距、朝向和同心。"""
import cv2
import numpy as np
from edge import _CIRCLE

COMPATIBLE = "黑色矩形背板相容"


def quad(points):
    # 凸包内面积最大四边形。一条对角线固定，另外两顶点分别取两侧最大的三角形高。
    hull=cv2.convexHull(points,clockwise=False).reshape(-1,2).astype(np.int64)
    m=len(hull)
    if m<4:
        return None
    best=0
    choices=set()
    for i in range(m):
        diff=hull-hull[i]
        cross=diff[:,0,None]*diff[None,:,1]-diff[:,1,None]*diff[None,:,0]
        spans=cross.max(1)-cross.min(1)
        mx=int(spans.max())
        if mx<best:
            continue
        if mx>best:
            best=mx
            choices=set()
        for j in np.flatnonzero(spans==best):
            u=cross[j]
            if not u.min()<0<u.max():
                continue
            for k in np.flatnonzero(u==u.min()):
                for h in np.flatnonzero(u==u.max()):
                    choices.add(tuple(sorted((i,int(j),int(k),int(h)))))
    if not choices:
        return None
    # 等面积多解全部保留。必须所有可能的外框解都支持白孔，才记录几何相容。
    return [hull[list(idx)].astype(float)for idx in sorted(choices)]


def warped_circle(q,p,axes,basis):
    # 外接矩形映射到单位正方形后，未知长宽比只产生轴向伸缩。内圆仍是一条轴向椭圆。
    # 不假设圆心在外板正中。把非轴向部分拿掉，再映回原图测量边缘的变化量。
    H=cv2.getPerspectiveTransform(np.array([[0,0],[1,0],[1,1],[0,1]],np.float32),q.astype(np.float32))
    if np.linalg.matrix_rank(H)<3:
        return None
    to_disk=np.eye(3)
    to_disk[:2,:2]=basis/axes[:,None]
    to_disk[:2,2]=-to_disk[:2,:2]@p
    h=to_disk@H
    C=h.T@np.diag([1.,1.,-1.])@h
    B=C[:2,:2]
    if np.linalg.eigvalsh(B)[0]<=0:
        return None
    center=-np.linalg.solve(B,C[:2,2])
    scale=float(center@B@center-C[2,2])
    if scale<=0:
        return None
    support=np.linalg.inv(B)*scale
    r=np.sqrt(np.diag(support))
    if np.any(center-r<0)or np.any(center+r>1):
        return None
    aligned=(_CIRCLE*r+center)
    hom=aligned@H[:,:2].T+H[:,2]
    if (hom[:,2]==0).any():
        return None
    v=hom[:,:2]/hom[:,2:]-p
    uv=v@basis.T
    grad=2*np.linalg.norm(uv/(axes*axes),axis=1)
    if not np.all(grad>0):
        return None
    err=(((uv/axes)**2).sum(1)-1)/grad
    return float(np.sqrt(np.mean(err*err)))


def backing(gray,record,records,outer_radius):
    # 取现有白圆检测的最大物理采样范围。触及外缘时明确输出未定，不假定外板封闭。
    x,y,a,b,angle,rms,_=record['edge']
    axes=np.array([a,b])/2
    uv=np.array([x,y])
    extent=float(outer_radius*axes.max())
    lower=np.maximum(0,np.floor(uv-extent).astype(int))
    upper=np.minimum(gray.shape[::-1],np.ceil(uv+extent).astype(int)+1)
    roi=np.ascontiguousarray(gray[lower[1]:upper[1],lower[0]:upper[0]])
    p=uv-lower
    cos,sin=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    basis=np.array([[cos,sin],[-sin,cos]])
    boundary=(_CIRCLE*axes)@basis+p
    def out(why,**extras):
        return dict(supported=why==COMPATIBLE,reason=why,**extras)
    if (boundary<0).any()or (boundary>=np.asarray(roi.shape[::-1])-1).any():
        return out('圆边界越出画面')
    g=cv2.remap(roi,boundary[:,None,:].astype(np.float32),None,cv2.INTER_LINEAR)
    mid=float(np.median(g))
    mask=(roi<=mid).astype(np.uint8)
    j,k=np.rint(p).astype(int)
    if mask[k,j]:
        return out('圆心不在亮区',threshold=mid)
    cnt,support=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE)
    if support is None:
        return out('无暗区',threshold=mid)
    ins=[i for i,c in enumerate(cnt)if support[0,i,3]>=0 and cv2.pointPolygonTest(c,tuple(p),False)>0]
    if len(ins)!=1:
        return out('无唯一闭合内孔',threshold=mid,count=len(ins))
    parent=int(support[0,ins[0],3])
    outer=cnt[parent]
    left,top,w,h=cv2.boundingRect(outer)
    if min(left,top)==0 or top+h==roi.shape[0] or left+w==roi.shape[1]:
        return out('暗区延伸到取样边界',threshold=mid)
    holes=int(np.count_nonzero(support[0,:,3]==parent))
    embedded=[q['index']for q in records if cv2.pointPolygonTest(outer,tuple(np.array(q['edge'][:2])-lower),False)>=0]
    common=dict(threshold=mid,holes=holes,embedded_candidate_indices=embedded)
    if holes!=1 or embedded!=[record['index']]:
        return out('板内多处亮区',**common)
    corners=quad(outer)
    if corners is None or len(outer)<5:
        return out('外板无完整四边形',**common)
    ellipse=cv2.fitEllipseDirect(outer)
    if not np.isfinite([*ellipse[0],*ellipse[1],ellipse[2]]).all() or min(ellipse[1])<=0:
        return out('外缘模型不可比',**common)
    # 比较真实外轮廓与两种外板模型覆盖的像素。保留两种差异和每一个同面积解。
    actual=np.zeros(roi.shape,np.uint8)
    cv2.drawContours(actual,[outer],0,1,cv2.FILLED)
    other=np.zeros_like(actual)
    cv2.ellipse(other,ellipse,1,cv2.FILLED)
    ellipse_diff=int(np.count_nonzero(actual!=other))
    alternatives=[]
    for Q in corners:
        model=np.zeros_like(actual)
        cv2.fillConvexPoly(model,Q.astype(np.int32),1)
        quad_diff=int(np.count_nonzero(model!=actual))
        er=warped_circle(Q,p,axes,basis)
        alternatives.append(dict(corners=(Q+lower).astype(int).tolist(),different=quad_diff,orthogonal_px=er))
    details=dict(**common,ellipse_different=ellipse_diff,solutions=alternatives,ellipse_bound_px=max(1.,rms))
    if not all(t['different']<ellipse_diff for t in alternatives):
        return out('矩形外板无一致优势',**details)
    if not all(t['orthogonal_px']is not None for t in alternatives):
        return out('四边形未包住整个白圆',**details)
    if not all(t['orthogonal_px']<=max(1.,rms)for t in alternatives):
        return out('矩形与白圆射影关系不相容',**details)
    return out(COMPATIBLE,**details)


def observe(gray,candidates,outer_radius):
    # 与相机内外参、多视交会、历史编号完全分离。只写入本图实测候选自身的附加证据。
    active=[dict(index=k,edge=row['edge'])for k,row in enumerate(candidates)if row['status']=='实测']
    for record in active:
        candidates[record['index']]['backing']=backing(gray,record,active,outer_radius)
