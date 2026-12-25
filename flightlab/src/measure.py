"""亚像素测量采用完整封闭的白斑等亮度轮廓和法向半高宽。"""
from tracks import *
from heat import read,infer,propose
import cv2,torch,time,sys
from concurrent.futures import ThreadPoolExecutor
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
def batch_model(out,folder):
    out.mkdir()
    model=infer(folder)
    # 四路同时处理，每一组只用本时刻图像。
    propose(model,np.zeros((4,750,1024),np.uint8))
    timings=[]
    t0=time.perf_counter()
    with (out/'measurements.jsonl').open('x') as fp,ThreadPoolExecutor(4) as pool:
        for i,frame in enumerate(FRAMES):
            t=time.perf_counter()
            gray,im=zip(*pool.map(read,[files(c,frame) for c in CAMS]))
            a=time.perf_counter()
            coarse=propose(model,im)
            b=time.perf_counter()
            fine=list(pool.map(measure,zip(gray,coarse)))
            t1=time.perf_counter()
            timings.append([a-t,b-a,t1-b,t1-t])
            fp.write(json.dumps(dict(frame=int(frame),points=fine,coarse=[z.tolist() for z in coarse]))+'\n')
            if i%40==0:print('processed',i,'seconds',round(t1-t0,2),'peaks',sum(map(len,coarse)),'ellipse',sum(map(len,fine)),flush=True)
    elapsed=time.perf_counter()-t0
    dt=np.array(timings)
    np.savetxt(out/'time.csv',dt,delimiter=',',header='read_resize_s,network_s,edge_s,total_s')
    print('elapsed',elapsed,'fps',len(dt)*4/elapsed,'seconds',dt.sum(0),'percentile',np.percentile(dt,[50,95],axis=0))
if __name__=='__main__':batch_model(LAB/'output'/sys.argv[1],LAB/'work'/sys.argv[2])
