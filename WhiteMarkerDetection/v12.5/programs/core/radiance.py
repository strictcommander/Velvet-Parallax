"""从原始灰度图找孔心。圆的数量、间距、朝向和机身外形均不输入。"""
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import json
import time
import cv2
import numpy as np
import edge
import backing
import symmetry
from source import bitmap,image_path
from calibration_io import now
from kernels import compile_reader, start_engine, library

SCALE=4
DIRECTIONS=48
THETA=2*np.pi*np.arange(DIRECTIONS)/DIRECTIONS
U=np.column_stack((np.cos(THETA),np.sin(THETA)))
RAD=np.array([0.,.5,1.5,2.,2.5,3.,4.,5.,6.,7.,8.])


def peaks(q, dmax, dg):
    if q.dtype != np.uint8 or q.ndim != 2 or not q.flags.c_contiguous or max(q.shape)>5000:
        raise ValueError('峰值检测需要连续八位灰度图，缩小后各边不超过 5000 像元')
    out = np.empty((q.size, 3), np.int32)
    n = library().ordered_peaks(q.ctypes.data, *q.shape, dmax, dg, out.ctypes.data, len(out))
    if n == -4:
        raise MemoryError('峰值检测内存不足')
    if n < 0 or n > len(out):
        raise ArithmeticError('峰计数或图像规格错误')
    return out[:n].copy()


def area4(gray):
    # 原图是未压缩 BMP 底行优先的反向行视图。整四倍时每个目标像元覆盖恰好 16 个原始像元。
    h, w = gray.shape
    if (gray.dtype != np.uint8 or gray.strides[1] != 1 or not w <= -gray.strides[0] <= 20000
            or min(h, w) < 4 or max(h, w) > 20000 or h % 4 or w % 4):
        raise ValueError('整四倍面积缩放需要符合尺寸的反向行序八位灰度位图')
    dst = np.empty((h // 4, w // 4), np.uint8)
    if library().reduce4(gray[::-1].ctypes.data, -gray.strides[0], h, w, dst.ctypes.data):
        raise ArithmeticError('整四倍面积缩放未完成')
    return dst


def hypotheses(q, scale):
    span = int(112 / np.min(scale)) + 1
    seq = peaks(q, span, 8)
    if not len(seq):
        return []
    a = np.empty((len(seq), 8), np.int32)
    count = library().moments4(q.ctypes.data, *q.shape, seq.ctypes.data, len(seq), span, a.ctypes.data)
    if count == -4:
        raise MemoryError('超水平集矩计算内存不足')
    if count != len(seq):
        raise ArithmeticError('超水平集面积与尺寸检查失败')
    x, y, n, mx, my, mxx, mxy, myy = a.astype(float).T
    # 质心定位原式使用除法，中心矩原式使用面积倒数；不可把两者混用。
    inv = 1. / n
    px, py = mx * inv, my * inv
    P = (np.column_stack((x + mx/n, y + my/n)) + .5) * scale - .5
    m = np.empty((len(seq), 2, 2))
    m[:, 0, 0] = mxx - mx * px
    m[:, 0, 1] = m[:, 1, 0] = mxy - mx * py
    m[:, 1, 1] = myy - my * py
    G = 4 * np.outer(scale, scale) * (m / n[:, None, None] + np.eye(2)/12.)
    return [(P[k], G[k], int(a[k, 2]), int(seq[k, 1]), int(seq[k, 2])) for k in range(len(seq))]


def rings(gray, records):
    if not records:
        return []
    means, G, n, g, s = zip(*records)
    P = np.ascontiguousarray(means, dtype=np.float64)
    A = np.linalg.cholesky(G)
    uv = np.ascontiguousarray(np.einsum('id,nkd->nik', U, A))
    r, d = len(RAD), DIRECTIONS
    if (len(P)*r >= 32767 or gray.dtype != np.uint8 or gray.ndim != 2 or max(gray.shape) >= 32767
            or P.shape != (len(P), 2) or uv.shape != (len(P), d, 2)):
        raise ValueError('灰度图格式或采样批量不符')
    # 画幅内外仍按双精度坐标判断。仅传给 OpenCV 插值器的采样坐标转为单精度。
    coords = np.empty((len(P), r, d, 2), np.float32)
    ok = np.empty((len(P), r, d), np.uint8)
    lib = library()
    rc = lib.ring_coords(P.ctypes.data, uv.ctypes.data, RAD.ctypes.data, len(P), r, d,
                         gray.shape[1], gray.shape[0], coords.ctypes.data, ok.ctypes.data)
    if rc != len(P):
        raise ArithmeticError('圆环坐标未算完')
    vals = cv2.remap(gray[::-1], coords.reshape(-1, d, 2), None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT).reshape(len(P), r, d)
    good = np.empty((len(P), d), bool)
    if lib.ring_test(vals.ctypes.data, ok.ctypes.data, len(P), r, d, good.ctypes.data) != len(P):
        raise ArithmeticError('圆环判据未算完')
    cover = good.mean(1)
    return [dict(p=P[k].tolist(), moments=G[k].tolist(), levels=[s[k], g[k]], area=n[k],
                 cover=float(cover[k])) for k in np.flatnonzero(cover >= .6)]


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
    # 仅整数四倍使用精确面积和。其余倍率按真实像元交叠面积积分。
    if tuple(4*n for n in dims)==tuple(size):
        q=area4(gray)
    else:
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
