"""等亮度轮廓与灰度剖面的原图测点。"""
import numpy as np
import cv2
a0=np.linspace(0,2*np.pi,96,endpoint=False)
circle=np.stack((np.cos(a0),np.sin(a0)),1)
def sample(im,pts):
    return cv2.remap(im,pts.astype(np.float32),None,cv2.INTER_LINEAR).astype(float)
def fit(im,uv):
    # 阈值分割只负责确定连通区域。正式椭圆由独立的两侧灰度平台确定。
    x,y=np.rint(uv).astype(int)
    x0=max(0,x-72);y0=max(0,y-72)
    roi=im[y0:y+73,x0:x+73]
    if min(roi.shape)<75:return None
    pos=uv-[x0,y0]
    _,binary=cv2.threshold(roi,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    contours,_=cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    feasible=[]
    for c in contours:
        if len(c)<25 or cv2.contourArea(c,oriented=True)>-70:continue
        u,v,w,h=cv2.boundingRect(c)
        if u<1 or v<1 or u+w>=roi.shape[1] or v+h>=roi.shape[0]:continue
        ctr,ab,ang=cv2.fitEllipseDirect(c)
        if np.linalg.norm(ctr-pos)>22 or not (4<=min(ab)<=max(ab)<=112):continue
        feasible.append((ctr,ab,ang))
    if len(feasible)!=1:return None
    ctr,ab,ang=feasible[0]
    sa,ca=np.sin(np.radians(ang)),np.cos(np.radians(ang))
    rot=np.array([[ca,sa],[-sa,ca]])
    axes=np.array(ab)*.5
    boundary=(circle*axes)@rot+ctr
    norm=(circle/axes)@rot
    norm/=np.linalg.norm(norm,axis=1,keepdims=True)
    # 沿图像椭圆法线取样，内侧距离不超过短半轴。
    spread=min(8.,axes.min()*.8)
    ds=np.linspace(-spread,spread,41)
    coords=boundary[:,None,:]+norm[:,None,:]*ds[:,None]
    if (coords.min()<=0 or coords[:,:,0].max()>=roi.shape[1]-1 or coords[:,:,1].max()>=roi.shape[0]-1):return None
    z=sample(roi,coords)
    hi=z[:,:4].mean(1);lo=z[:,-4:].mean(1)
    half=z-((hi+lo)/2)[:,None]
    hits=(half[:,:-1]>=0)&(half[:,1:]<0)
    if (hi-lo).min()<16 or not np.all(hits.sum(1)==1):return None
    i,j=np.nonzero(hits)
    d=ds[j]+(ds[1]-ds[0])*half[i,j]/(half[i,j]-half[i,j+1])
    contour=boundary+norm*d[:,None]
    center,diam,theta=cv2.fitEllipseDirect(contour.astype('f'))
    sa,ca=np.sin(np.radians(theta)),np.cos(np.radians(theta))
    local=(contour-center)@np.array([[ca,-sa],[sa,ca]])
    radii=np.array(diam)*.5
    dnormal=((local/radii)**2).sum(1)-1
    grad=2*np.linalg.norm(local/radii**2,axis=1)
    if not np.all(grad>0):return None
    rms=np.sqrt(np.mean((dnormal/grad)**2))
    if rms>1.25 or not np.isfinite(rms):return None
    return [center[0]+x0,center[1]+y0,*diam,theta,rms,float(np.mean(hi-lo))]
def measure(pair):
    gray,pts=pair
    found=[]
    for x,y,p in pts:
        r=fit(gray,np.array([x,y]))
        if r is not None:found.append([float(p),*r])
    return found
