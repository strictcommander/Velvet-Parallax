"""v8_HeatmapCNN。网络学习圆心热图，每个峰值在原始灰度图中单独测量。"""
from tracks import *
import cv2,torch,time,sys
import torch.nn as nn
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
def layer(a,b,k=3,s=1,d=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,d*(k//2),dilation=d,bias=False),nn.BatchNorm2d(b),nn.ReLU())
def net():
    return nn.Sequential(layer(1,16,5,2),layer(16,24),layer(24,32,3,2),layer(32,48),
                         layer(48,48),layer(48,48,3,1,2),layer(48,48,3,1,2),layer(48,32),nn.Conv2d(32,1,1))
def read(file):
    g=cv2.imread(str(file),cv2.IMREAD_GRAYSCALE)
    if g is None or g.shape!=(3000,4096):raise IOError(file)
    return g,cv2.resize(g,(1024,750),interpolation=cv2.INTER_AREA)
def patches(i_c):
    i,c,pts=i_c
    # 只将完整识别出四点的画面用作背景监督，避免把真点错误标为背景。
    im=read(files(CAMS[c],FRAMES[i]))[1]
    full=len(pts)==4
    pts=(pts+.5)/4-.5
    rnd=np.random.default_rng(i*4+c)
    centers=list(pts)
    if full:
        centers.extend(rnd.uniform([80,80],[944,670],(6,2)))
    result=[]
    for xy in centers:
        origin=np.floor(xy).astype(int)-80
        roi=cv2.getRectSubPix(im,(160,160),tuple((origin+79.5).astype(float)))
        q=np.full((4,2),-1000,np.float32)
        q[:len(pts)]=pts-origin
        result.append((roi,q,full))
    return result
def prepare(out):
    train=~validation_frames()
    # 整块保留时间段，并额外排除全部历史人工核对画面。
    sources=legacy()
    v4=legacy('v4')[:,:,1]
    if not np.all(np.isfinite(v4[...,0])|~np.isfinite(sources[:,:,1,0])):raise ValueError('右翼参照集发生变化')
    sources[:,:,1]=v4
    exclude=json.loads(one('v6/datasets/pilot_review_*/manual_reviews.json').read_text())['reviews']
    jobs=[]
    for i,c in np.argwhere(np.isfinite(sources[...,0]).any(-1)&train[:,None]):
        if f'{CAMS[c]}_{FRAMES[i]:06d}' in exclude:continue
        a=sources[i,c]
        jobs.append((int(i),int(c),a[np.isfinite(a[:,0])]))
    with ThreadPoolExecutor(4) as pool:
        r=[sample for items in pool.map(patches,jobs) for sample in items]
    g,q,b=map(np.asarray,zip(*r))
    print('train',len(jobs),g.shape,flush=True)
    np.savez(out/'patches.npz',g=g,q=q,b=b,indices=np.array([r[:2] for r in jobs]))
def learn(out,steps=1800):
    torch.manual_seed(83)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    data=np.load(out/'patches.npz')
    g,q,b=[torch.from_numpy(data[k]).cuda() for k in ('g','q','b')]
    model=net().cuda().to(memory_format=torch.channels_last)
    nn.init.constant_(model[-1].bias,-3.)
    optim=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001,fused=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.003,total_steps=steps,pct_start=.08)
    # 卷积网格零点对齐输入首像素，输出步长相当于原图十六个像素。
    v=torch.arange(32,device='cuda')*4.
    grid=torch.stack(torch.meshgrid(v,v,indexing='xy'),-1)[None,None]
    n=96
    def rand(*size):return torch.rand(*size,device='cuda')
    start=time.perf_counter()
    for step in range(steps):
        idx=torch.randint(len(g),(n,),device='cuda')
        ang=rand(n)*6.283185307
        scale=.76+.49*rand(n)
        cs=ang.cos()*scale;sn=ang.sin()*scale
        A=torch.stack((cs,sn,-sn,cs),1).view(n,2,2)
        delta=rand(n,1,2)*48-24
        pts=(q[idx]-79.5)@A+63.5+delta
        # 由输出坐标反求输入位置，严格同步图像与标签的几何变换。
        B=A.transpose(1,2)/scale[:,None,None].square()
        M=torch.cat((B.transpose(1,2)*.8,(-delta@B/80).transpose(1,2)),2)
        coords=F.affine_grid(M,(n,1,128,128),align_corners=False)
        x=F.grid_sample(g[idx,None].float()/255,coords,align_corners=False,padding_mode='border')
        x=((x*(.6+rand(n,1,1,1)*.85)+.08*(rand(n,1,1,1)-.5))+torch.randn_like(x)*rand(n,1,1,1)*.025).clamp(0,1)
        d2=(grid-pts[:,:,None,None]).square().sum(-1).amin(1,keepdim=True)
        target=torch.exp(-d2/(2*4.0**2))
        supervised=b[idx,None,None,None]|(d2<45**2)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(x.contiguous(memory_format=torch.channels_last)).float()
        pred=logits.sigmoid()
        loss=((target-pred).abs().square()*F.binary_cross_entropy_with_logits(logits,target,reduction='none')*supervised).sum()/n
        if not torch.isfinite(loss):raise FloatingPointError('loss')
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sch.step()
        if (step+1)%200==0 or step==0:
            print('step',step+1,round(loss.item(),5),'elapsed',round(time.perf_counter()-start,2),flush=True)
    model.eval()
    torch.save(model.state_dict(),out/'network.pt')
def infer(out):
    model=net()
    model.load_state_dict(torch.load(out/'network.pt',map_location='cpu',weights_only=True))
    model.cuda().eval()
    model.to(memory_format=torch.channels_last)
    for m in model:
        if isinstance(m,nn.Sequential):
            m[0]=torch.nn.utils.fuse_conv_bn_eval(m[0],m[1])
            m[1]=nn.Identity()
    return model
@torch.inference_mode()
def propose(model,small):
    x=torch.from_numpy(np.stack(small)).cuda()[:,None].float()/255.
    with torch.autocast('cuda',dtype=torch.float16):
        h=model(x.contiguous(memory_format=torch.channels_last)).sigmoid().float()
    m=(h==F.max_pool2d(h,3,1,1))&(h>=.12)
    b,_,v,u=m.nonzero().T
    ans=torch.stack((b,u*16+1.5,v*16+1.5,h[b,0,v,u]),dim=1).cpu().numpy()
    return [ans[ans[:,0]==i,1:] for i in range(len(small))]
if __name__=='__main__':
    folder=LAB/'work'/sys.argv[1]
    if 'prepare' in sys.argv:
        folder.mkdir()
        prepare(folder)
    if 'learn' in sys.argv:learn(folder)
