"""从原始灰度图找孔心。圆的数量、间距、朝向和机身外形均不输入。"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import ctypes
import subprocess
import json
import time
import cv2
import numpy as np
import edge
import backing
import symmetry
from source import bitmap,image_path
from calibration_io import now
SCALE=4
_fn=None

def compile_reader(out):
    binary=out/'libregions.so'
    if binary.exists():
        raise FileExistsError(binary)
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-fPIC','-shared',
        str(Path(__file__).with_name('extremal.cpp')),'-o',str(binary)],check=True)
    return binary

def start_engine(library):
    global _fn
    cv2.setNumThreads(1)
    _fn=ctypes.CDLL(str(library)).regional_peaks
    typ=ctypes.c_int
    _fn.restype=typ
    _fn.argtypes=[ctypes.c_void_p,typ,typ,typ,typ,ctypes.c_void_p,typ]

def peaks(q,dmax,dg):
    out=np.empty((q.size,3),np.int32)
    n=_fn(q.ctypes.data,*q.shape,dmax,dg,out.ctypes.data,len(out))
    if n<0 or n>len(out):
        raise ArithmeticError('峰计数或图像规格错误')
    return out[:n].copy()

DIRECTIONS=48
THETA=2*np.pi*np.arange(DIRECTIONS)/DIRECTIONS
U=np.column_stack((np.cos(THETA),np.sin(THETA)))
RAD=np.array([0.,.5,1.5,2.,2.5,3.,4.,5.,6.,7.,8.])
def hypotheses(q,scale):
 # 亮峰的半灰差超水平集近似圆孔投影。按像元面积作二阶矩；均匀椭圆的协方差恰为平方半轴的四分之一。
 span=int(112/np.min(scale))+1
 records=[]
 for i,g,s in peaks(q,span,8):
  y,x=divmod(int(i),q.shape[1]);level=(int(g)+int(s))//2
  x0=max(x-span,0);y0=max(y-span,0)
  mask=np.uint8(q[y0:y+span+1,x0:x+span+1]>level)
  n,_,_,box=cv2.floodFill(mask,None,(x-x0,y-y0),2,flags=4)
  if n<1 or max(box[2:])>span:raise ArithmeticError('投影尺寸不一致')
  y1,x1,w,h=box[1],box[0],box[2],box[3]
  m=cv2.moments(np.uint8(mask[y1:y1+h,x1:x1+w]==2),binaryImage=True)
  if n!=m['m00']:raise ArithmeticError('超水平集面积不一致')
  point=((np.array([x0+x1+m['m10']/n,y0+y1+m['m01']/n])+.5)*scale-.5)
  G=4*np.outer(scale,scale)*(np.array([[m['mu20'],m['mu11']],[m['mu11'],m['mu02']]])/n+np.eye(2)/12.)
  records.append((point,G,n,int(g),int(s)))
 return records
def rings(gray,records):
 if not records:return []
 means,G,n,g,s=zip(*records)
 P=np.asarray(means)
 A=np.linalg.cholesky(G)
 uv=np.einsum('id,nkd->nik',U,A)
 # 直接在原像素采样。图外方向不产生正证据，四个边界条件与图像方向无关。
 coords=P[:,None,None,:]+uv[:,None,:,:]*RAD[None,:,None,None]
 coords[...,1]=gray.shape[0]-1-coords[...,1]
 vals=cv2.remap(gray[::-1],coords.astype(np.float32).reshape(-1,DIRECTIONS,2),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).reshape(len(P),len(RAD),DIRECTIONS).astype(float)
 ok=(coords[...,0]>=0)&(coords[...,1]>=0)&(coords[...,0]<gray.shape[1]-1)&(coords[...,1]<gray.shape[0]-1)
 white=np.minimum(vals[:,0],vals[:,1])
 dark=np.maximum(vals[:,2],vals[:,3])
 outside=np.where(ok[:,4:],vals[:,4:],-1).max(1)
 # 暗环需同时暗于孔内和外侧。沿用独立边缘拟合要求的8灰阶和60%方向覆盖。
 good=ok[:,:4].all(1)&(white-dark>=8)&(outside-dark>=8)
 cover=good.mean(1)
 ids=np.flatnonzero(cover>=.6)
 return [dict(p=P[k].tolist(),moments=G[k].tolist(),levels=[s[k],g[k]],area=n[k],cover=float(cover[k])) for k in ids]

def reconstruct(gray,seeds):
 ans=[]
 for k,r in enumerate(seeds):
  entry=dict(**r,status='无独立边缘解')
  z=edge.fit(gray,np.asarray(r['p']),packed=True)
  if z is not None:
   entry['edge']=list(map(float,z))
   p=np.array(z[:2])
   # 同步取此时此机原图，按原有对称光度拟合独立精化，输出拟合失败及原始测量。
   start=np.maximum(0,(p//64).astype(int)*64-64)
   stop=np.minimum(np.array(gray.shape[::-1]),(p//64).astype(int)*64+128)
   image=gray[start[1]:stop[1],start[0]:stop[0]]
   try:
    y,stats=symmetry.fit(image,p-start,z[2:4],z[4])
   except ArithmeticError as exc:
    entry['status']=str(exc)
   else:
    entry.update(status='实测',point=(y+start).tolist(),quality=list(map(float,stats)))
  ans.append(entry)
 return ans

def read_frame(job):
    path,size,frame,camera_index=job
    tic=time.perf_counter()
    gray=bitmap(path,size)
    dims=tuple(max(1,int(round(n/SCALE))) for n in size)
    scale=np.asarray(size)/dims
    q=cv2.resize(gray[::-1],dims,interpolation=cv2.INTER_AREA)[::-1].copy()
    records=hypotheses(q,scale)
    proposals=[]
    # 单批采样图尺寸满足 OpenCV 的有符号像素索引范围。
    for k in range(0,len(records),1024):
        proposals.extend(rings(gray,records[k:k+1024]))
    start=time.perf_counter()
    found=reconstruct(gray,proposals)
    for item in found:
        if item['status']!='实测':
            continue
        shift=np.asarray(item['point'])-item['p']
        item['radial2']=float(shift@np.linalg.solve(item['moments'],shift))
        if item['radial2']>1:
            item['status']='原图拟合中心落在本亮区外'
    end=time.perf_counter()
    # 主测量已经结束。只在本机原图仍在内存时独立检查背板，不更改中心、录取条件或定名。
    backing.observe(gray,found,float(np.max(RAD)))
    meta=dict(frame=frame,camera_index=camera_index,regions=len(records),candidates=found,
              search_s=start-tic,measure_s=end-start,backing_s=time.perf_counter()-end)
    return q,meta

def transition(before,after,source,target,scale):
    # 前向和反向各自从实测圆心出发。只有预测分别落入对端的同一实测椭圆，才能建议一条相邻证据边。
    a,b=source,target
    if not a or not b:
        return [],dict(reason='相邻两图存在无测量的一端')
    def forward(q,r,items):
        center=np.array([z['point'] for z in items])
        x=((center+.5)/scale-.5).astype(np.float32).reshape(-1,1,2)
        y,ok,_=cv2.calcOpticalFlowPyrLK(q,r,x,None,winSize=(31,31),maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
        y=(y.reshape(-1,2)+.5)*scale-.5
        alive=ok.ravel().astype(bool)
        if not np.isfinite(y[alive]).all():
            raise ArithmeticError('光流给出非有限位置')
        y[~alive]=np.nan
        return y
    def rad2(pred,items):
        centers=np.array([z['edge'][:2] for z in items])
        axes=np.array([z['ellipse'] for z in items])
        angle=np.deg2rad(axes[:,2])
        u=np.cos(angle)
        v=np.sin(angle)
        R=np.stack((u,-v,v,u),axis=-1).reshape(-1,2,2)
        d=np.einsum('abi,bij->abj',pred[:,None,:]-centers,R)
        return ((2*d/axes[None,:,:2])**2).sum(2)
    fwd=forward(before,after,a)
    rev=forward(after,before,b)
    x=rad2(fwd,b)
    y=rad2(rev,a).T
    support=(x<=1.)&(y<=1.)
    links=[(a[i]['row'],b[j]['row'],float(x[i,j]),float(y[i,j])) for i,j in zip(*np.nonzero(support))]
    def records(items,p):
        return [[r['row'],z.tolist() if np.isfinite(z).all() else None] for r,z in zip(items,p,strict=True)]
    return links,dict(forward=records(a,fwd),reverse=records(b,rev))

def scan(root,cameras,sizes,frames,timestamps,held,out,workers,lib):
    count=len(cameras)
    jobs=iter((image_path(root,k,f),sizes[c],int(f),c) for f in frames for c,k in enumerate(cameras))
    previous={}
    groups=[[] for _ in frames]
    links=[[] for _ in frames]
    m=0
    plate=[]
    with (out/'候选测量.jsonl').open('x',encoding='utf8') as fp, (out/'相邻帧双向对应.jsonl').open('x',encoding='utf8') as ft:
        with ProcessPoolExecutor(max_workers=workers,initializer=start_engine,initargs=(lib,)) as pool:
            active=deque()
            def submit():
                job=next(jobs,None)
                if job is not None:
                    active.append(pool.submit(read_frame,job))
            for _ in range(workers*2):
                submit()
            step=0
            while active:
                q,record=active.popleft().result()
                submit()
                i,c=divmod(step,count)
                f=int(frames[i])
                if f!=record['frame'] or c!=record['camera_index']:
                    raise ArithmeticError('图像读取次序异常')
                nodes=[]
                for k,r in enumerate(record['candidates']):
                    if r['status']!='实测':
                        continue
                    nodes.append(dict(frame=f,camera=c,row=m,index=k,point=r['point'],ellipse=r['edge'][2:5],
                                      rms=r['edge'][5],edge=r['edge'],quality=r['quality']))
                    r['row']=m
                    # 属于导出阶段的单机证据，绝不混入几何节点或训练样本。
                    proof=r['backing']
                    plate.append((m,f,c,k,proof['supported'],proof['reason']))
                    m+=1
                record.update(camera=cameras[c],timestamp=int(timestamps[i,c]),held=None if held is None else bool(held[i]))
                fp.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
                if i:
                    last,prev=previous[c]
                    if held is not None and held[i]!=held[i-1]:
                        pairs,info=[],dict(reason='开发与留出时段边界')
                    else:
                        scale=np.array(sizes[c])/np.array(q.shape[::-1])
                        pairs,info=transition(last,q,prev,nodes,scale)
                    links[i].extend(pairs)
                    info.update(first=int(frames[i-1]),last=f,camera=cameras[c],pairs=pairs)
                    ft.write(json.dumps(info,ensure_ascii=False,allow_nan=False)+'\n')
                previous[c]=(q,nodes)
                groups[i].extend(nodes)
                step+=1
                if step%(32*count)==0:
                    print(now(),'提点',step,'/',count*len(frames),'实测',m,flush=True)
    if step!=count*len(frames):
        raise ArithmeticError('原图未读完')
    return groups,links,plate
