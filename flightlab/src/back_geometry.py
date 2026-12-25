"""飞机背面边线几何。离线估计与正面白点分开保存，所有像素来自同一时刻原图。"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
from collections import defaultdict
import csv,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from tracks import LAB,ROOT,FRAMES,FIRST,CAMS,MARKS,files,validation_frames
from recording import save,table,addline,now,ticks
cv2.setNumThreads(1)
WORK=LAB/'work/rig_review/back'
def newrun(label):
    q=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    folder=WORK/f'{q}_{label}'
    folder.mkdir(parents=True)
    print(folder,flush=True)
    return folder
def event(folder,stage,**data):
    addline(folder/'events.jsonl',dict(at=now(),stage=stage,**data))
def source():
    path,=LAB.glob('v8.2/results/*/association.npz')
    data=np.load(path)
    poses=data['poses']
    T,P,X=data['T'],data['P'],data['body']
    if P.shape!=(4,5) or poses.shape!=(len(FRAMES),3,4):raise ValueError('期望四机 RADIAL 模型')
    C=-np.einsum('cij,ci->cj',T[:,:,:3],T[:,:,3])
    return T,P,C,X,poses,data['obs'],path
def orient(poses,C):
    ray=C-poses[...,None,:,3]
    return (ray*poses[...,None,:,2]).sum(-1)/np.linalg.norm(ray,axis=-1)
def under(R,A):
    return R@A[:,:3].T+A[:,3]
def proj(x,t,p):
    q=x@t[:,:3].T+t[:,3]
    if np.any(q[...,2]<=0):raise ArithmeticError('模型超出相机正深度区域')
    a=q[...,:2]/q[...,2:]
    r=(a*a).sum(-1,keepdims=True)
    return p[:1]*a*(1.+r*(p[3:4]+p[4:5]*r))+p[1:3]
def skew(x):
    m=np.zeros((*x.shape,3))
    a,b,c=np.moveaxis(x,-1,0)
    m[...,0,1]=-c;m[...,0,2]=b
    m[...,1,0]=c;m[...,1,2]=-a
    m[...,2,0]=-b;m[...,2,1]=a
    return m
def view_jac(body,A,t,p):
    # 世界系左乘局部转角，平移以主翼中心计。
    r=body@A[:,:3].T
    world=r+A[:,3]
    q=world@t[:,:3].T+t[:,3]
    z=q[:,2:3]
    if np.any(z<=0):raise ArithmeticError('模型超出相机正深度区域')
    uv=q[:,:2]/z
    f,cx,cy,k1,k2=p
    d=(uv*uv).sum(1,keepdims=True)
    scale=1.+d*(k1+k2*d)
    D=np.broadcast_to(np.eye(2,3),(len(q),2,3)).copy()
    D[:,:,2]=-uv
    J=(f/z)[:,:,None]*(scale[:,:,None]*np.eye(2)+(2*k1+4*k2*d)[:,:,None]*(uv[:,:,None]*uv[:,None,:]))@D@t[:,:3]
    return f*uv*scale+p[1:3],np.concatenate([-J@skew(r),J],axis=-1)
def step(A,v):
    return np.column_stack([Rotation.from_rotvec(v[:3]).as_matrix()@A[:,:3],A[:,3]+v[3:]])
def delta(A,B):
    return np.r_[Rotation.from_matrix(B[:,:3]@A[:,:3].T).as_rotvec(),B[:,3]-A[:,3]]
def read(item):
    frame,c=item
    start=time.perf_counter()
    im=cv2.imread(str(files(CAMS[c],frame)),0)
    if im is None or im.shape!=(3000,4096) or im.dtype!=np.uint8:raise IOError('缺少原图')
    return im,time.perf_counter()-start
def summary(vals):
    a=np.asarray(vals)
    if not np.isfinite(a).all():raise ArithmeticError('不能用非有限值计算统计')
    if not a.size:return dict(n=0)
    return dict(n=int(a.size),p50=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(np.max(a)),rmse=float(np.sqrt(np.mean(a*a))))

# 用机体轴系描述被测直线的名义采样段。单位 m，x 向机头，y 向右，z 向下。
# 线段仅指定搜索对象，位置与方向分别通过各机位的跨时刻投影联合标定。
LINES=[
 ('尾翼后沿', [(-.492,-.19,.007),(-.492,.19,.002)],[-.44,0,.006]),
 ('尾翼右端', [(-.483,.211,.003),(-.430,.199,.003)],[-.454,.135,.003]),
 ('尾翼左端', [(-.483,-.213,.011),(-.430,-.203,.011)],[-.454,-.147,.011]),
 ('尾翼右前沿',[(-.395,.052,.005),(-.412,.17,.002)],[-.46,.123,.003]),
 ('尾翼左前沿',[(-.394,-.052,.013),(-.412,-.17,.016)],[-.46,-.123,.014]),
 ('主翼右端', [(-.035,.608,.006),(.023,.589,.006)],[0,.52,.006]),
 ('主翼右外前沿',[(.062,.373,.004),(.039,.559,.004)],[-.006,.47,.005]),
 ('主翼右外后沿',[(-.067,.368,.009),(-.045,.584,.009)],[-.006,.47,.008]),
 ('主翼右内前沿',[(.067,.088,.011),(.067,.30,.011)],[0,.19,.01]),
 ('主翼右内后沿',[(-.071,.088,.01),(-.071,.30,.01)],[0,.19,.01]),
 ('主翼左端', [(-.035,-.608,.006),(.023,-.589,.006)],[0,-.52,.006]),
 ('主翼左外前沿',[(.062,-.373,.004),(.039,-.559,.004)],[-.006,-.47,.005]),
 ('主翼左外后沿',[(-.067,-.368,.009),(-.045,-.584,.009)],[-.006,-.47,.008]),
 ('主翼左内前沿',[(.067,-.088,.011),(.067,-.30,.011)],[0,-.19,.01]),
 ('主翼左内后沿',[(-.071,-.088,.01),(-.071,-.30,.01)],[0,-.19,.01])]
BLIND=[(153,166),(183,196),(383,396),(647,660),(797,810)]
def blind_mask():
    return np.logical_or.reduce([(FRAMES>=a)&(FRAMES<=b) for a,b in BLIND])
def line_basis(pair):
    v=pair[1]-pair[0]
    _,_,u=np.linalg.svd(v[None,:],full_matrices=True)
    return u[1:]
def prepare_model():
    pair=np.array([v[1] for v in LINES])
    ref=np.array([v[2] for v in LINES])
    basis=np.stack([line_basis(a) for a in pair])
    return pair,ref,basis
def frame_pack(F,T,P,C,X,A,y):
    # 只有已知正面姿态的非保留时刻参与形状测量，验证区的像素和姿态均不进入标定。
    reject=blind_mask()|validation_frames()
    support=np.isfinite(y[...,0]).sum(1)
    keep=(~reject)&np.isfinite(A[:,0,0])&((support>=2).sum(1)>=3)
    sides=orient(A,C)
    items=[]
    for c in range(4):
        # 两面可见时使用同一实体的外轮廓，内侧白点本身不作轮廓拟合输入。
        for side in (-1.,1.):
            ids=np.flatnonzero(keep&(sides[:,c]*side>.25))
            if not len(ids):continue
            use=ids[np.unique(np.linspace(0,len(ids)-1,min(len(ids),F),dtype=int))]
            items.extend((int(FRAMES[i]),c) for i in use)
    return sorted(items)
