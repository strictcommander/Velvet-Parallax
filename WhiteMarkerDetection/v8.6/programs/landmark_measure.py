"""v8.2 原图测量。搜索窗只由热图给定，亚像素中心只由当前图像的可见明暗边缘求出。"""
import cv2
import numpy as np
import math
_NEIGHBORS=tuple((u,v) for u in (-16,0,16) for v in (-16,0,16) if u or v)
_THETA=np.arange(96)*2*np.pi/96
_CIRCLE=np.column_stack([np.cos(_THETA),np.sin(_THETA)])
def _ellipse(points):
    if len(points)<6:return None
    center,diam,degrees=cv2.fitEllipseDirect(np.ascontiguousarray(points,dtype='f'))
    if not (2<=min(diam)<=max(diam)<=112):return None
    if not np.isfinite([*center,degrees]).all():return None
    angle=math.radians(degrees)
    c,s=math.cos(angle),math.sin(angle)
    R=np.array([[c,s],[-s,c]])
    a=np.array(diam)*.5
    uv=(points.reshape(-1,2)-center)@R.T/a
    err=np.linalg.norm(uv,axis=1)-1
    return np.array(center),a,R,degrees,float(np.sqrt(np.mean(err*err)))
def _regions(roi,seed):
    # 用 Otsu 类间方差最优阈值划分灰度层级；轮廓来源于局部超水平集。
    q,_=cv2.threshold(roi,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    lo=float(roi.min());hi=float(roi.max())
    for z in (q, .5*(q+lo), .5*(q+hi), .25*(3*q+lo), .25*(3*q+hi)):
        _,mask=cv2.threshold(roi,z,255,cv2.THRESH_BINARY)
        cnts,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            if len(c)<12 or cv2.contourArea(c,oriented=True)>=0:continue
            x,y,w,h=cv2.boundingRect(c)
            if abs(x+(w-1)*.5-seed[0])>22 or abs(y+(h-1)*.5-seed[1])>22:continue
            fit=_ellipse(c[:,0])
            if fit is None or fit[-1]>.20 or np.linalg.norm(fit[0]-seed)>22:continue
            yield fit
def _gradient(gx,gy,img,initial,border):
    # 像素积分和散焦将理想阶跃变成平滑边缘。每条外法线上亮到暗的梯度峰给出边界位置。
    fit=initial
    for _ in range(2):
        center,r,R,deg,err=fit
        outer=(_CIRCLE*r)@R+center
        normal=(_CIRCLE/r)@R
        normal/=np.sqrt((normal*normal).sum(1,keepdims=True))
        width=min(8.,max(1.5,float(r.min())*.4))
        offset=np.linspace(-width,width,2*math.ceil(width*2)+1)
        coords=(outer[:,None]+normal[:,None]*offset[:,None]).astype('f')
        # 不使用边界外推。只有导数所需像素全部位于原图内时才纳入拟合。
        valid=((coords[:,:,0]>=border)&(coords[:,:,0]<img.shape[1]-border)&(coords[:,:,1]>=border)&(coords[:,:,1]<img.shape[0]-border)).all(1)
        profile=cv2.remap(gx,coords,None,cv2.INTER_CUBIC)*(-normal[:,0,None])
        profile-=cv2.remap(gy,coords,None,cv2.INTER_CUBIC)*normal[:,1,None]
        ends=cv2.remap(img,coords[:,[0,-1],:].copy(),None,cv2.INTER_LINEAR)
        contrast=ends[:,0]-ends[:,1]
        peak=profile.argmax(1)
        valid&=(peak>0)&(peak<len(offset)-1)&(contrast>=8)
        i=np.flatnonzero(valid)
        if len(i)<.6*len(_CIRCLE):return None
        j=peak[i]
        a,b,c=profile[i,j-1],profile[i,j],profile[i,j+1]
        # 以极值附近三点插值抛物线，求连续坐标的最大值。
        den=2*b-a-c
        if not np.all(den>0):return None
        displacement=offset[j]+.5*(c-a)*(offset[1]-offset[0])/den
        pts=outer[i]+normal[i]*displacement[:,None]
        fit=_ellipse(pts)
        if fit is None or fit[-1]>.15:return None
    center,r,R,deg,err=fit
    u=(pts-center)@R.T
    grad=2*np.linalg.norm(u/(r*r),axis=1)
    if not np.all(grad>0):return None
    dist=((u/r)**2).sum(1)-1.
    rms=float(np.sqrt(np.mean((dist/grad)**2)))
    if not np.isfinite(rms):return None
    return center,r,R,deg,rms,float(contrast[i].mean()),len(i)
def fit(gray,uv,packed=False):
    x,y=np.rint(uv).astype(int)
    left=max(0,x-72);top=max(0,y-72)
    img=gray[top:y+73,left:x+73]
    if min(img.shape)<75:return None
    # 倒序 BMP 的负行跨度会在每次阈值处理时触发转换。只连续化当前窗口，原像素值不变。
    if packed:img=np.ascontiguousarray(img)
    seed=uv-[left,top]
    proposals=list(_regions(img,seed))
    if not proposals:return None
    # 用标准化径向误差最小的轮廓初始化边缘测量。
    start=min(proposals,key=lambda g:g[-1])
    # 高斯导数的尺度随短半轴变化，使不同成像大小具有一致的平滑比例，最小尺度受采样间距限制。
    sigma=max(.7,min(start[1])*.075)
    radius=math.ceil(sigma*3)
    n=2*radius+1
    img=cv2.GaussianBlur(img.astype('f'),(n,n),sigma)
    gx=cv2.Scharr(img,cv2.CV_32F,1,0,scale=1/32)
    gy=cv2.Scharr(img,cv2.CV_32F,0,1,scale=1/32)
    # 高斯核、Scharr 与双三次插值分别需要 radius、1 和 2 个像素的额外邻域。
    result=_gradient(gx,gy,img,start,radius+3)
    if result is None:return None
    center,r,R,deg,rms,contrast,count=result
    if np.linalg.norm(center-seed)>22:return None
    if not (0<=center[0]<img.shape[1] and 0<=center[1]<img.shape[0]):return None
    return [center[0]+left,center[1]+top,*list(2*r),deg,rms,contrast]
def maxima(pts):
    """把步长 16 原像素、相同热值的八连通区域视为一个极大值。"""
    cells={(float(u),float(v)):float(p) for u,v,p in pts}
    if len(cells)!=len(pts):raise ValueError('热图网格坐标重复')
    for u,v,p in pts:
        key=float(u),float(v)
        if key not in cells:continue
        peak=cells.pop(key)
        queue=[key]
        # 仅搜索窗使用平台质心。最终点由原图独立测量，绝不平均两个测量坐标。
        for x,y in queue:
            for dx,dy in _NEIGHBORS:
                adj=(x+dx,y+dy)
                if cells.get(adj)==peak:
                    queue.append(adj)
                    del cells[adj]
        count=len(queue)
        yield sum(a for a,b in queue)/count,sum(b for a,b in queue)/count,peak
def measure(pair,packed=False):
    gray,pts=pair
    answers=[]
    for x,y,p in maxima(pts):
        result=fit(gray,np.array([x,y]),packed)
        if result is not None:answers.append([float(p),*result])
    return answers
