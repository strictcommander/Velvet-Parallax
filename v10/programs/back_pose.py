"""每帧的背面边线独立测量。保留块中的白点姿态只在记录落盘后读取作对照。"""
from back_edges import *
def pack(shape,n=22):
    a=np.load(shape)
    points=samples(a['lines'],n)
    return points,a['inner']
def observe(im,A,t,p,points,inside,radius,blur):
    z=points.reshape(-1,3)
    uv,J=view_jac(z,A,t,p)
    coordinates=uv.reshape(*points.shape[:2],2)
    anchors=proj(under(inside,A),t,p)
    nrm,ds=normals(coordinates,anchors)
    raw,valid=extract(im,coordinates,nrm,radius)
    slope=intensity_slope(raw,blur)
    peaks=peak_data(slope)
    keep=valid.reshape(-1)[peaks[0]]
    data=[u[keep] for u in peaks]
    # 将真实峰强度另存，折算信息量时考虑投影边缘的几何误差与梯度噪声两项。
    a=data[2].astype(float)
    q=a*a/(a*a+4.**2)
    return uv,nrm.reshape(-1,2),J,(data[0],data[1],q),a
def linearize(fields,delta,sigma):
    obs=[]
    for c,(uv,nrm,J,peaks,raw_amp) in fields.items():
        H=(nrm[:,None,:]@J)[:,0,:]
        pred=H@delta
        ids,t,amp=strongest(peaks,len(uv),pred,sigma)
        obs.append((np.full(len(ids),c),ids,H[ids],t,amp))
    return tuple(np.concatenate(a,axis=0) for a in zip(*obs))
def irls(fields,sigmas):
    q=np.zeros(6)
    for sigma in sigmas:
        for step_id in range(10):
            cams,ids,J,target,amp=linearize(fields,q,sigma)
            if len(ids)<6:return None
            err=target-J@q
            # 梯度幅度反映阶跃定位信息。对大于局部支持的孤立强边缘使用柯西似然。
            weight=amp/(1.+(err/sigma)**2)
            A=J.T*weight
            H=A@J
            if np.linalg.matrix_rank(H)<6:return None
            update=np.linalg.solve(H,A@err)
            q+=update
            if np.linalg.norm(update)<1.e-6:break
    return q
def fit_frame(initial,images,T,P,shape):
    points,ref=shape
    A=initial.copy()
    start=time.perf_counter()
    for r,blur,scales in [(30,1.45,(7.,4.)),(16,1.,(3.,2.,1.35))]:
        fields={c:observe(im,A,T[c],P[c],points,ref,r,blur) for c,im in images.items()}
        d=irls(fields,scales)
        if d is None:return None
        A=step(A,d)
    fields={c:observe(im,A,T[c],P[c],points,ref,15,1.) for c,im in images.items()}
    cams,ids,J,obs,amp=linearize(fields,np.zeros(6),1.75)
    reference=np.stack([fields[c][0][j] for c,j in zip(cams,ids)])
    norm=np.stack([fields[c][1][j] for c,j in zip(cams,ids)])
    bound=(abs(obs)<3.)&(amp>.5)
    group=ids//points.shape[1]
    intensity=np.sqrt((4.**2)*amp/(1.-amp))
    measured=reference+norm*obs[:,None]
    evidence=np.column_stack((cams,group,ids%points.shape[1],reference,norm,obs,amp,intensity,measured,bound))
    coverage=np.bincount(cams[bound]*len(LINES)+group[bound],minlength=4*len(LINES)).reshape(4,-1)
    return A,coverage,evidence,time.perf_counter()-start
def errors(A,B):
    s=delta(A,B)
    return [float(np.linalg.norm(s[3:])*1000.),float(np.degrees(np.linalg.norm(s[:3])))]


def conditioning(A,raw,T,P,shape,C):
    # 每条线整体偏移会让同一条线上的样本相关。以相机和物理边编号分组报告几何信息。
    points,_=shape
    n=points.shape[1]
    labels=raw[:,0].astype(int)*len(LINES)+raw[:,1].astype(int)
    keep=(np.abs(raw[:,7])<3.)&(raw[:,8]>.5)
    # 梯度定位信息按强度饱和，每条实体边共有的误差不靠增加样本数抵消。
    indices=raw[:,1].astype(int)*n+raw[:,2].astype(int)
    m=np.bincount(labels[keep],minlength=4*len(LINES))
    if not np.any(keep):return np.zeros(10)
    B=np.zeros((len(raw),6))
    for cam in np.unique(raw[:,0].astype(int)):
        q=raw[:,0]==cam
        _,J=view_jac(points.reshape(-1,3)[indices[q]],A,T[cam],P[cam])
        B[q]=(raw[q,None,5:7]@J)[:,0,:]
    # 一条完整边总信息量为一个独立单位，部分可见按其长度比例折算。
    H=(B[keep].T*(raw[keep,8]/n))@B[keep]
    values=np.linalg.eigvalsh(H)
    nfull=(m>=n//2).sum()
    ncams=(m.reshape(4,-1).max(1)>=n//2).sum()
    angle=orient(A,C)
    return np.array([values[0],values[-1],np.sum(keep),nfull,ncams,
                     np.median(np.abs(raw[keep,7])),np.sum(raw[keep,8]),np.max(angle),
                     np.count_nonzero((m.reshape(4,-1)[:,:5].max(1)>=n//2)),
                     np.count_nonzero((m.reshape(4,-1)[:,5:].max(1)>=n//2))])


def anchors(begin,end,direction,eligible):
    f=begin-1 if direction==1 else end+1
    q=np.where(eligible&((FRAMES-f)*direction<=0))[0][::direction]
    if len(q)<2:raise ValueError('独立时段缺少两个可用边界帧')
    return q[-2:]
def run_interval(interval,sign,source_data,shape,pool,dump=False):
    t,p,c,x,reference,original,path=source_data
    a,b=interval
    first=anchors(a,b,sign,np.isfinite(reference[:,0,0])&~blind_mask())
    trail=[(int(i),reference[i].copy()) for i in first]
    timestamps,rel=ticks()
    time_s=rel.mean(1)
    records=[]
    for frame in range(a,b+1)[::sign]:
        i=frame-FIRST
        started=now()
        t0=time.perf_counter()
        (j,A),(k,B)=trail[-2:]
        # 前两次几何测量只提供非线性求解初值，不向目标函数增加任何历史坐标约束。
        rate=(time_s[i]-time_s[k])/(time_s[k]-time_s[j])
        seed=step(B,delta(A,B)*rate)
        available=np.flatnonzero(orient(seed,c)>0)
        if len(available)<2:
            print('stop: no stereo',frame)
            break
        decoded=list(pool.map(read,[(frame,v) for v in available]))
        t1=time.perf_counter()
        ims={int(cam):v[0] for cam,v in zip(available,decoded)}
        fit=fit_frame(seed,ims,t,p,shape)
        if fit is None:
            print('stop: rank',frame)
            break
        D,cnt,raw,seconds=fit
        if not np.isfinite(D).all():raise ArithmeticError('数值无效')
        tail=cnt[:,:5].sum(1);wing=cnt[:,5:].sum(1)
        quality=conditioning(D,raw,t,p,shape,c)
        row=dict(quality=quality,frame=frame,idx=i,sign=sign,prev_ids=[int(FRAMES[j]),int(FRAMES[k])],A=D,seed=seed,started=started,finished=now(),
            support=cnt,wing=wing,tail=tail,read=t1-t0,edge=seconds,wall=time.perf_counter()-t0,
            cameras=available.tolist(),individual_s=[v[1] for v in decoded],raw=raw if dump else None)
        records.append(row)
        trail.append((i,D))
        if (np.maximum(wing,tail)>0).sum()<2 or not wing.sum() or not tail.sum():
            print('stop: unobservable',frame,flush=True)
            break
    return records

def measure(directory,intervals,data,shape,shape_path,label):
    # 仅开放界外姿态用于给出两个初值，待测区和预留区所有标记点观测均不传给估计函数。
    t,p,c,x,poses,observations,path=data
    reference=poses.copy()
    target=masks(intervals)
    reference[target|blind_mask()]=np.nan
    masked=(t,p,c,x,reference,None,path)
    stamp,rel=ticks()
    # 两个文件均来自本次输出，归档后仍可按相对路径找到。
    event(directory,'原图逐帧拟合开始',mode=label,source=str(path.relative_to(directory.parent)),shape=str(shape_path.relative_to(directory.parent)),intervals=intervals)
    samples_per_edge=shape[0].shape[1]
    clock=time.perf_counter()
    records=[]
    with ThreadPoolExecutor(3) as pool:
        for a,b in intervals:
            for sign in (1,-1):
                rec=run_interval((a,b),sign,masked,shape,pool,dump=True)
                records.extend(rec)
                event(directory,'分段单向测量',first=a,last=b,sign=sign,measured=len(rec),frames=b-a+1)
                print('segment',a,b,'sign',sign,'n',len(rec),flush=True)
    if not records:raise ArithmeticError('没有可比较的双向测量')
    h,w=len(FRAMES),len(LINES)
    trial=np.full((2,h,3,4),np.nan)
    predicted=np.full_like(trial,np.nan)
    geometry=np.full((2,h,10),np.nan)
    counts=np.zeros((2,h,4,w),np.int16)
    scores=np.full((2,h),np.nan)
    offsets=np.full((2,h,2),-1,np.int64)
    raw=[]
    n=0
    for rec in records:
        d=0 if rec['sign']==1 else 1
        i=rec['idx']
        trial[d,i]=rec['A']
        predicted[d,i]=rec['seed']
        geometry[d,i]=rec['quality']
        counts[d,i]=rec['support']
        k=rec['raw']
        # 两次求解独立保留，仅比较同帧原图的有向边缘支持。姿态没有平滑或平均。
        scores[d,i]=np.sum(k[:,8]/(1.+(k[:,7]/1.35)**2))
        offsets[d,i]=n,n+len(k)
        raw.append(k)
        n+=len(k)
    with (directory/'evidence.npz').open('xb') as f:
        np.savez(f,frames=FRAMES,signs=np.array([1,-1]),offsets=offsets,raw=np.vstack(raw),
                 columns=np.array('相机编号,轮廓编号,采样号,预计x,预计y,法向x,法向y,有向距离,梯度信息权重,梯度,实测x,实测y,内点'.split(',')),
                 predicted=predicted,exposure_ticks=stamp,relative_seconds=rel,lines=np.array([v[0] for v in LINES]))
    table(directory/'逐视角采集.csv','帧号,方向,相机,图片名,设备时间戳,相对时间_秒,解码时间_秒,初始化前帧,初始化后帧,开始_北京时间,结束_北京时间'.split(','),
          ([r['frame'],r['sign'],CAMS[c],files(CAMS[c],r['frame']).name,stamp[r['idx'],c],rel[r['idx'],c],sec,*r['prev_ids'],r['started'],r['finished']]
           for r in records for c,sec in zip(r['cameras'],r['individual_s'])))
    table(directory/'逐帧耗时.csv','帧号,方向,读图_秒,拟合_秒,总用时_秒,开始_北京时间,结束_北京时间'.split(','),
          ([r['frame'],r['sign'],r['read'],r['edge'],r['wall'],r['started'],r['finished']] for r in records))
    seconds=time.perf_counter()-clock
    with (directory/'direct.npz').open('xb') as f:
        np.savez(f,frames=FRAMES,signs=np.array([1,-1]),T=t,P=p,body=x,trial=trial,geometry=geometry,target=target,
                 columns=np.array('最小特征值,最大特征值,内点总数,有支持轮廓数,相机数,法向残差中位数,信息权重和,最大正向夹角余弦,可见尾翼相机数,可见主翼相机数'.split(',')),
                 support=counts,scores=scores,samples_per_edge=samples_per_edge,seconds=seconds,source=str(path.relative_to(directory.parent)),
                 lines_path=str(shape_path.relative_to(directory.parent)))
    event(directory,'双向原始测量已封存',seconds=seconds,records=len(records),profiles=n)
    return directory/'direct.npz'
def masks(intervals):
    return np.logical_or.reduce([(FRAMES>=a)&(FRAMES<=b) for a,b in intervals])

def select(path):
    data=np.load(path)
    trial=data['trial']
    forward,reverse=trial
    okay=np.isfinite(trial[:,:,0,0])
    h=len(FRAMES)
    both=okay.all(0)
    discrepancy=np.full((h,2),np.nan)
    for i in np.flatnonzero(both):discrepancy[i]=errors(forward[i],reverse[i])
    shape=data['support']
    majority=shape*2>=int(data['samples_per_edge'])
    wing_cameras=majority[:,:,:,5:].any(-1)
    tail_cameras=majority[:,:,:,:5].any(-1)
    # 有效观测要求主翼和尾翼分别在至少两台相机中有边线获得至少一半采样支持，且法向约束独立。
    eig=data['geometry'][:,:,0]
    rank=eig>data['geometry'][:,:,1]*np.finfo(float).eps*6
    measured=(wing_cameras.sum(2)>=2)&(tail_cameras.sum(2)>=2)&rank
    # 这是双初值的重复性检查，不代表外部真值误差保证。
    repeat=(discrepancy[:,0]<=10.)&(discrepancy[:,1]<=1.)
    valid=both&repeat&measured.all(0)
    candidates=np.full_like(forward,np.nan)
    winner=np.zeros(h,dtype=np.int8)
    scores=data['scores']
    q=np.where(okay,scores,-np.inf).argmax(0)
    chosen=(q,np.arange(h))
    selected=trial[chosen]
    candidates[valid]=selected[valid]
    winner[valid]=np.array([1,-1])[q[valid]]
    support=shape[chosen]
    return dict(frames=FRAMES,T=data['T'],P=data['P'],body=data['body'],poses=candidates,valid=valid,
                forward=forward,reverse=reverse,candidate=selected,candidate_direction=np.where(okay.any(0),np.array([1,-1])[q],0),
                chosen_direction=winner,measured=measured,repeat=repeat,target=data['target'],
                position_difference_mm=discrepancy[:,0],angle_difference_deg=discrepancy[:,1],
                support=support,camera_line_count=majority[chosen].sum(-1),camera_inlier_count=support.sum(-1),
                inlier_count=support.sum((1,2)),candidate_normal_error_px=data['geometry'][chosen][:,5],
                forward_support=shape[0],reverse_support=shape[1],direct_seconds=data['seconds'])
