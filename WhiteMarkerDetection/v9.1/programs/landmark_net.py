"""使用固定的合成训练权重估计原图局部区域。"""
from pathlib import Path
from time import perf_counter
import math
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.nn import functional as F
import landmark_measure as edge
from tracks import *
SIDE=72
SCALE=2
RADIUS=SIDE*SCALE//2
def block(cin,cout,k=3,d=1):
    return nn.Sequential(nn.Conv2d(cin,cout,k,padding=(k//2)*d,dilation=d,bias=False),
                         nn.BatchNorm2d(cout),nn.ReLU())

def network():
    # 输入灰度、有效像素掩膜和搜索窗位置通道。所有卷积保持原网格分辨率。
    return nn.Sequential(block(4,16,5),block(16,16),block(16,16,d=2),block(16,16,d=4),
                         block(16,16,d=8),block(16,16,d=4),block(16,16,d=2),block(16,8),nn.Conv2d(8,1,1))

def pixel_grid(device):
    axis=(torch.arange(SIDE,device=device,dtype=torch.float32)-(SIDE-1)*.5)*SCALE
    x,y=torch.meshgrid(axis,axis,indexing='xy')
    return x[None],y[None]

def channels(image,mask,grid):
    x,y=grid
    mean=(image*mask).sum((1,2),keepdim=True)/mask.sum((1,2),keepdim=True)
    normalized=(image-mean)*mask
    return torch.stack((normalized,mask,(x/RADIUS).expand_as(image),(y/RADIUS).expand_as(image)),1).contiguous(memory_format=torch.channels_last)

def load(path):
    net=network()
    net.load_state_dict(torch.load(Path(path)/'network.pt',map_location='cpu',weights_only=True))
    net.cuda().eval().to(memory_format=torch.channels_last)
    for b in net:
        if isinstance(b,nn.Sequential):
            b[0]=torch.nn.utils.fuse_conv_bn_eval(b[0],b[1])
            b[1]=nn.Identity()
    return net

def crop(gray,uv):
    # 144 像素方窗。越界部分在输入中明确掩膜，最终的梯度定位不允许外推。
    x,y=np.rint(uv).astype(int)
    h,w=gray.shape
    lo=np.maximum([0,0],[x-RADIUS,y-RADIUS])
    hi=np.minimum([w,h],[x+RADIUS,y+RADIUS])
    ox,oy=x-RADIUS,y-RADIUS
    img=gray[lo[1]:hi[1],lo[0]:hi[0]]
    x1,y1=lo-[ox,oy]
    x2,y2=hi-[ox,oy]
    if img.shape!=(RADIUS*2,RADIUS*2):
        arr=np.zeros((RADIUS*2,RADIUS*2),np.uint8)
        arr[y1:y2,x1:x2]=img
    else:arr=img
    small=cv2.resize(arr,(SIDE,SIDE),interpolation=cv2.INTER_AREA)
    return small,(x1,y1,x2,y2),[x-.5,y-.5]

def region_moments(logit,patch):
    """在一个连通白斑的假设下极大化像素分割对数似然。"""
    # 白斑所在的亮区必须高于同一搜索窗内暗类的平均灰度。
    # 通过 Otsu 最小类内方差划分亮暗，避免把机翼外缘与白斑之间的暗带算成同一实体。
    _,binary=cv2.threshold(patch,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    dark=cv2.mean(patch,cv2.bitwise_not(binary))[0]
    active=((logit>0)&(patch>dark)).astype(np.uint8)
    count,labels,stats,centers=cv2.connectedComponentsWithStats(active,connectivity=8)
    invalid=[0.,0.,0.,0.,0.,0.]
    if count<2:return invalid
    # 其余全部像素解释为背景，则保留某个前景域能增加的对数似然等于其 logit 之和。
    scores=np.bincount(labels.ravel(),weights=logit.ravel(),minlength=count)
    domain=(stats[:,cv2.CC_STAT_AREA]>=6)&(np.sum(((centers-(SIDE-1)*.5)*SCALE)**2,axis=1)<=22**2)
    domain[0]=False
    ids=np.flatnonzero(domain)
    if not len(ids):return invalid
    winners=ids[scores[ids]==scores[ids].max()]
    if len(winners)!=1:return invalid
    k=int(winners[0])
    j,i=np.where(labels==k)
    x=(i-(SIDE-1)*.5)*SCALE
    y=(j-(SIDE-1)*.5)*SCALE
    cx,cy=x.mean(),y.mean()
    u=x-cx;v=y-cy
    return [len(i),cx,cy,4*np.mean(u*u),4*np.mean(u*v),4*np.mean(v*v)]

@torch.inference_mode()
def moments(net,gray,box,grid,region="whole"):
    x,y=grid
    px=x+RADIUS-.5;py=y+RADIUS-.5
    bounds=torch.from_numpy(np.asarray(box,np.float32)).to(x.device)[:,:,None,None]
    known=((px>=bounds[:,0])&(py>=bounds[:,1])&(px+1<bounds[:,2])&(py+1<bounds[:,3])).float()
    image=torch.from_numpy(np.stack(gray)).to(x.device).float()/255.
    c=channels(image,known,grid)
    with torch.autocast(device_type=x.device.type,dtype=torch.float16,enabled=x.is_cuda):
        logits=net(c)[:,0].float()
    if region=="connected":
        values=logits.cpu().numpy()
        if not np.isfinite(values).all():raise FloatingPointError('分割输出数值异常')
        return np.asarray([region_moments(v,p) for v,p in zip(values,gray)])
    if region!="whole":raise ValueError('未知的椭圆区域定义')
    w=(logits>0).float()
    area=w.sum((1,2))
    mass=area.clamp_min(1)
    cx=(w*x).sum((1,2))/mass
    cy=(w*y).sum((1,2))/mass
    u=x-cx[:,None,None];v=y-cy[:,None,None]
    xx=4*(w*u*u).sum((1,2))/mass
    xy=4*(w*u*v).sum((1,2))/mass
    yy=4*(w*v*v).sum((1,2))/mass
    return torch.stack((area,cx,cy,xx,xy,yy),1).cpu().numpy()

def initial(descriptor,origin):
    area,cx,cy,xx,xy,yy=descriptor
    if area<6:return None
    eig,U=np.linalg.eigh(np.array([[xx,xy],[xy,yy]],float))
    if not (1.<=eig[0]<=eig[1]<=56**2):return None
    r=np.sqrt(eig)
    c,s=U[:,0]
    R=np.array([[c,s],[-s,c]])
    return np.asarray(origin)+[cx,cy],r,R,math.degrees(math.atan2(s,c)),0.

def refine(item):
    gray,uv,origin,descriptor=item
    x,y=np.rint(uv).astype(int)
    left=max(0,x-RADIUS);top=max(0,y-RADIUS)
    win=gray[top:y+RADIUS+1,left:x+RADIUS+1]
    if min(win.shape)<75:return None
    start=initial(descriptor,np.array(origin)-[left,top])
    if start is None:return None
    sigma=max(.7,float(start[1][0])*.075)
    radius=math.ceil(sigma*3)
    n=2*radius+1
    img=cv2.GaussianBlur(win.astype('f'),(n,n),sigma)
    gx=cv2.Scharr(img,cv2.CV_32F,1,0,scale=1/32)
    gy=cv2.Scharr(img,cv2.CV_32F,0,1,scale=1/32)
    result=edge._gradient(gx,gy,img,start,radius+3)
    if result is None:return None
    center,r,R,deg,rms,contrast,count=result
    if np.linalg.norm(center-(uv-[left,top]))>22:return None
    if not (0<=center[0]<win.shape[1] and 0<=center[1]<win.shape[0]):return None
    return [center[0]+left,center[1]+top,*list(2*r),deg,rms,contrast]

class Estimator:
    def __init__(self,weights,region="whole"):
        if region not in {"whole","connected"}:raise ValueError("未知的椭圆区域定义")
        self.region=region
        self.net=load(weights)
        self.grid=pixel_grid('cuda')
    def batch(self,gray,peaks,pool=None,timing=None):
        if len(gray)!=len(peaks):raise ValueError('输入视图数不匹配')
        output=[[] for _ in gray]
        queries=[(i,np.array([x,y]),p) for i,row in enumerate(peaks) for x,y,p in edge.maxima(row)]
        if not queries:
            if timing is not None:timing.update(count=0,crop_s=0.,forward_s=0.,edge_s=0.)
            return output
        begin=perf_counter()
        patches,box,orig=zip(*(crop(gray[i],xy) for i,xy,p in queries))
        ready=perf_counter()
        estimate=moments(self.net,patches,box,self.grid,self.region)
        if not np.isfinite(estimate).all():raise FloatingPointError('网络预测数值异常')
        solved=perf_counter()
        data=((gray[i],xy,origin,desc) for (i,xy,p),origin,desc in zip(queries,orig,estimate))
        values=map(refine,data) if pool is None else pool.map(refine,data)
        for (i,xy,p),r in zip(queries,values):
            if r is not None:output[i].append([p,*r])
        if timing is not None:
            timing.update(count=len(queries),crop_s=ready-begin,forward_s=solved-ready,edge_s=perf_counter()-solved)
        return output
    def __call__(self,pair):
        gray,peaks=pair
        return self.batch([gray],[peaks])[0]
