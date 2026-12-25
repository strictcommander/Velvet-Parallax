"""v9_EllipseNet。热图定位后回归白斑的灰度区域和区域二阶矩。仅以解析投影生成监督。"""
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
import recording
from recording import Session,table,save,now

SIDE=72
SCALE=2
RADIUS=SIDE*SCALE//2
SEED=986
FOLDER=LAB/'work'/'landmark_review'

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
def synthetic(n,grid):
    # 解析椭圆覆盖范围取自目标的尺度量级。噪声、曝光扫掠和不同底板只作用于输入，不移动标签。
    x,y=grid
    def u(low=0.,high=1.):
        return low+(high-low)*torch.rand((n,1,1),device=x.device)
    theta=u(0,math.pi)
    sn,cs=torch.sin(theta),torch.cos(theta)
    cx,cy=u(-12.,12.),u(-12.,12.)
    a=u(11.,42.)
    b=torch.exp(torch.log(torch.ones_like(a)*1.35)+u()*(torch.log(a)-math.log(1.35)))
    tx=(x-cx)*cs+(y-cy)*sn
    ty=(y-cy)*cs-(x-cx)*sn
    qx,qy=tx/a,ty/b
    radius=torch.sqrt(qx.square()+qy.square()+1.e-8)
    # 平面法向距离的一阶近似，尺度单位为原始像素。
    den=torch.sqrt((qx/a).square()+(qy/b).square()+1.e-10)
    sdf=radius*(radius-1)/den
    target=torch.sigmoid(-sdf/.35)
    plate=u(.01,.26)
    contrast=torch.minimum(1.-plate,u(.14,1.05))
    light=u(-.0012,.0012)*x+u(-.0012,.0012)*y
    base=(plate+light).clamp(0.,.35)
    # 两条平行的白板边和正交的一条侧边，局部遮挡只作用在画幅边界，保留完整的解析轮廓目标。
    rim=(ty.abs()-(b+u(2.,26.))) / u(.65,3.)
    side=(tx.abs()-(a+u(1.,32.))) / u(.65,3.)
    background=u(.03,1.)
    region=torch.sigmoid(torch.maximum(rim,side))*(u()>.15)
    base=base*(1.-region)+background*region
    # 同一图案在快门期间作匀速运动。对称亚曝光积分，随机朝向与椭圆的长轴无关。
    angle=u(0,math.pi)
    length=u().square()*11.
    dx=torch.cos(angle)*length/a
    dy=torch.sin(angle)*length/b
    blur=u(.5,2.1)
    spot=torch.zeros_like(target)
    for k in (-.5,-.25,0.,.25,.5):
        h=qx+dx*k
        l=qy+dy*k
        rr=torch.sqrt(h*h+l*l+1.e-8)
        dist=rr*(rr-1.)/torch.sqrt((h/a).square()+(l/b).square()+1.e-10)
        spot.add_(torch.sigmoid(-dist/blur),alpha=.2)
    present=u()>=.15
    image=base+spot*contrast*present
    image=image*torch.exp(u(-.45,.35))+u(-.04,.04)+torch.randn_like(image)*u(.005,.03)
    # 随机单边截窗模拟靠近传感器边界的帧。确定输出坐标时不使用越界像素。
    cut=u()<.2
    d=(u()<.5)
    dist=u(16.,72.)
    mask=(~cut|torch.where(d,x<dist,x>-dist)).float().expand_as(image)
    return channels(image.clamp(0,1),mask,grid),target*present

def objective(logits,target):
    # 以每个斑点为单位平衡面积极不相同的目标，同时计算背景交叉熵和区域重合率。
    bce=F.binary_cross_entropy_with_logits(logits,target,reduction='none')
    pred=logits.sigmoid()
    a=target.sum((1,2))
    z=pred.sum((1,2))
    inter=(target*pred).sum((1,2))
    area=(bce*target).sum((1,2))/(a+1)
    dice=1-(2*inter+1)/(a+z+1)
    return bce.mean()+.1*area.mean()+dice.mean()

def train(log,steps=1600,n=64):
    with log.stage('synthesis'):
        torch.manual_seed(SEED)
        grid=pixel_grid('cuda')
        net=network().cuda().to(memory_format=torch.channels_last)
        torch.nn.init.constant_(net[-1].bias,-3.)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True,weight_decay=.001)
        schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003,total_steps=steps,pct_start=.08)
        save(log.out/'configuration.json',dict(model='EllipseNet',supervision='只使用解析合成的椭圆和背景，无真实图和旧版坐标',steps=steps,batch=n,seed=SEED,side=SIDE,scale=SCALE))
    with log.stage('training'):
        torch.cuda.reset_peak_memory_stats()
        rows=[]
        start=perf_counter()
        for i in range(1,steps+1):
            x,target=synthetic(n,grid)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=net(x)[:,0].float()
            loss=objective(logits,target)
            if not torch.isfinite(loss):raise FloatingPointError('训练损失非有限')
            loss.backward()
            opt.step()
            schedule.step()
            if i==1 or i%100==0 or i==steps:
                torch.cuda.synchronize()
                value=float(loss.detach())
                rows.append([i,now(),value,perf_counter()-start,torch.cuda.max_memory_allocated()/2**30])
                print(*rows[-1])
                log.update(completed_images=n*i)
        span=perf_counter()-start
        with (log.out/'network.pt').open('xb') as fp:torch.save(net.eval().state_dict(),fp)
        table(log.art/'合成训练记录.csv','更新步数,北京时间,批损失,累计秒,显存峰值GiB'.split(','),rows)
        save(log.out/'training_complete.json',dict(seconds=span,samples=n*steps,steps=steps,final_batch_loss=rows[-1][2],train_data='没有真实序列样本'))
    return log.out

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

def bitmap(item):
    c,n=item
    path=files(c,n)
    with path.open('rb') as fp:
        head=fp.read(54)
        if head[:2]!=b'BM' or int.from_bytes(head[10:14],'little')!=1078:raise ValueError('图片头错误')
        if int.from_bytes(head[18:22],'little')!=4096 or int.from_bytes(head[22:26],'little')!=3000:raise ValueError('图片尺寸变化')
        if int.from_bytes(head[28:30],'little')!=8 or int.from_bytes(head[30:34],'little')!=0:raise ValueError('位图必须为原始八位灰度')
        palette=np.frombuffer(fp.read(1024),np.uint8).reshape(256,4)
        if not np.all(palette[:,:3]==np.arange(256)[:,None]):raise ValueError('调色板不是灰度')
        return np.memmap(fp,dtype=np.uint8,mode='r',offset=1078,shape=(3000,4096))[::-1]
def replay(log,weights,region="whole"):
    from concurrent.futures import ThreadPoolExecutor
    with log.stage('load'):
        source=one('flightlab/v8_HeatmapCNN/results/*/measurements.jsonl')
        raw=[json.loads(s) for s in source.read_text().splitlines()]
        assert [r['frame'] for r in raw]==FRAMES.tolist()
        save(log.out/'configuration.json',dict(stage='预先计算的热图峰值到原图椭圆',source=source.parent.name,weights=weights.name,
              model='EllipseNet',region=region,notes='测速包括局部原图读取和网络分割、边缘定位。未计前级热图和后续身份分配。'))
        estimator=Estimator(weights,region)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    with log.stage('recognition'):
        per=[]
        start=perf_counter()
        with ThreadPoolExecutor(4) as pool,(log.out/'measurements.jsonl').open('x') as fh:
            for i,r in enumerate(raw):
                before=now();t=perf_counter()
                gray=list(pool.map(bitmap,[(cam,int(FRAMES[i])) for cam in CAMS]))
                opened=perf_counter()
                times={}
                output=estimator.batch(gray,r['coarse'],pool,times)
                end=perf_counter();after=now()
                n=int(FRAMES[i])
                item=log.call('ellipse',','.join(CAMS),[n]*4,times['count'],opened-t+times['crop_s'],None,times['forward_s'],end-t,torch.cuda.max_memory_allocated()/2**30)
                per.append([n,before,after,times['count'],sum(map(len,output)),opened-t,times['crop_s'],times['forward_s'],times['edge_s'],end-t,item['call_id']])
                fh.write(json.dumps(dict(frame=n,timestamp=r['timestamp'],coarse=r['coarse'],points=output,started=before,finished=after),allow_nan=False)+'\n')
                for j,cam in enumerate(CAMS):
                    log.times.append([cam,n,(opened-t+times['crop_s'])*1000,times['forward_s']*1000,(end-opened)*1000,(end-t)*1000,(end-t)>.08])
                log.status['completed_images']=(i+1)*4
                if i%32==0 or i+1==len(FRAMES):
                    print(now(),n,round(perf_counter()-start,3))
                    log.update(frame=n)
        wall=perf_counter()-start
        quality=dict(frames=len(raw),wall_seconds=wall,net_and_moments_s=sum(r[7] for r in per),
                     edges_s=sum(r[8] for r in per),peaks=sum(r[3] for r in per),measured=sum(r[4] for r in per))
        save(log.out/'recognition_complete.json',quality)
        table(log.art/'分阶段计时.csv','帧号,开始,就绪,峰值数,实测数,打开文件_秒,取窗含读取_秒,传输网络与矩_秒,边缘_秒,本组_秒,调用编号'.split(','),per)
        log.flush()
    print(quality)
def cli():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['train','measure'])
    parser.add_argument('--steps',type=int,default=1600)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--region',choices=['whole','connected'],default='whole',help='whole 沿用 v9 的全前景矩；connected 使用 v9.1 单连通区域矩')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    recording.LAB=FOLDER
    if args.mode=='train':
        with Session('v9_EllipseNet','合成椭圆训练',args.steps*args.batch,prefix='synthetic') as log:
            path=train(log,args.steps,args.batch)
        print(path)
    else:
        if args.weights is None:raise ValueError('必须给出训练目录')
        name='v9_EllipseNet' if args.region=='whole' else 'v9.1'
        with Session(name,'原图分割和梯度测量',2944) as log:
            replay(log,args.weights,args.region)
if __name__=='__main__':cli()
