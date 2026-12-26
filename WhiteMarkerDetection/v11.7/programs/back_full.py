"""四机固定参与的双向轮廓求解。"""
from back_pose import *
def run_interval(interval,sign,source_data,shape,pool):
    t,p,c,reference,time_s=source_data
    a,b=interval
    first=anchors(a,b,sign,np.isfinite(reference[:,0,0])&~blind_mask())
    trail=[(int(i),reference[i].copy()) for i in first]
    records=[]
    for frame in range(a,b+1)[::sign]:
        i=frame-FIRST
        started=now()
        t0=time.perf_counter()
        (j,A),(k,B)=trail[-2:]
        # 前两次几何测量只提供非线性求解初值，不向目标函数增加任何历史坐标约束。
        rate=(time_s[i]-time_s[k])/(time_s[k]-time_s[j])
        seed=step(B,delta(A,B)*rate)
        # 相机掠过机翼平面时，实体投影仍可测。固定使用全部原图，不按上一时刻的正反面删机位。
        available=range(4)
        decoded=list(pool.map(read,[(frame,v) for v in available]))
        t1=time.perf_counter()
        ims={int(cam):v[0] for cam,v in zip(available,decoded)}
        fit=fit_frame(seed,ims,t,p,shape)
        if fit is None:
            print('约束不满秩',frame)
            break
        D,cnt,raw,seconds=fit
        if not np.isfinite(D).all():raise ArithmeticError('数值无效')
        tail=cnt[:,:5].sum(1);wing=cnt[:,5:].sum(1)
        quality=conditioning(D,raw,t,p,shape,c)
        row=dict(quality=quality,frame=frame,idx=i,sign=sign,prev_ids=[int(FRAMES[j]),int(FRAMES[k])],A=D,seed=seed,started=started,finished=now(),
            support=cnt,wing=wing,tail=tail,read=t1-t0,edge=seconds,wall=time.perf_counter()-t0,
            cameras=list(available),individual_s=[v[1] for v in decoded],raw=raw)
        records.append(row)
        trail.append((i,D))
        if (np.maximum(wing,tail)>0).sum()<2 or not wing.sum() or not tail.sum():
            print('缺少可观测轮廓',frame,flush=True)
            break
    return records

def independent_pass(job):
    interval,sign,masked,shape=job
    # 每条方向链独立使用自己的两个初始姿态。不同方向无共享测量。
    with ThreadPoolExecutor(max_workers=1) as reader:
        return interval,sign,run_interval(interval,sign,masked,shape,reader)


def measure(directory,intervals,data,shape,shape_path,label,processes,checks):
    # 仅开放界外姿态用于给出两个初值，待测区和预留区所有标记点观测均不传给估计函数。
    t,p,c,x,poses,_,path=data
    reference=poses.copy()
    trial_mask=masks(intervals)
    check_mask=masks(checks) if checks else np.zeros_like(trial_mask)
    if np.any(trial_mask&check_mask) or np.any(check_mask&validation_frames()):
        raise ArithmeticError('轮廓检验与实际任务或相机留段重叠')
    target=trial_mask|check_mask
    reference[target|blind_mask()|validation_frames()]=np.nan
    stamp,rel=ticks()
    masked=(t,p,c,reference,rel.mean(1))
    # 两个文件均来自本次输出，归档后仍可按相对路径找到。
    event(directory,'原图逐帧拟合开始',mode=label,source=str(path.relative_to(directory.parent)),shape=str(shape_path.relative_to(directory.parent)),intervals=intervals,checks=checks)
    samples_per_edge=shape[0].shape[1]
    clock=time.perf_counter()
    records=[]
    groups=sorted(intervals+checks,key=lambda row:row[0]-row[1])
    jobs=((interval,sign,masked,shape) for interval in groups for sign in (1,-1))
    for (a,b),sign,rec in processes.map(independent_pass,jobs):
        records.extend(rec)
        event(directory,'分段单向测量',first=a,last=b,sign=sign,measured=len(rec),frames=b-a+1)
        print('轮廓',a,b,'方向',sign,'测量数',len(rec),flush=True)
    if not records:raise ArithmeticError('没有可比较的双向测量')
    elapsed=time.perf_counter()-clock
    def archive(folder,mask):
        rows=[r for r in records if mask[r['idx']]]
        return write_observations(folder,rows,mask,t,p,x,stamp,rel,samples_per_edge,path,shape_path,elapsed)
    direct=archive(directory,trial_mask)
    check=None
    if checks:
        folder=directory.parent/'outline_audit'
        folder.mkdir()
        check=archive(folder,check_mask)
    return direct,check


def write_observations(directory,records,target,t,p,x,stamp,rel,samples_per_edge,path,shape_path,elapsed):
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
        np.savez(f,frames=FRAMES,signs=np.array([1,-1]),offsets=offsets,raw=np.vstack(raw) if raw else np.empty((0,13)),
                 columns=np.array('相机编号,轮廓编号,采样号,预计x,预计y,法向x,法向y,有向距离,梯度信息权重,梯度,实测x,实测y,内点'.split(',')),
                 predicted=predicted,exposure_ticks=stamp,relative_seconds=rel,lines=np.array([v[0] for v in LINES]))
    table(directory/'逐视角采集.csv','帧号,方向,相机,图片名,设备时间戳,相对时间_秒,解码时间_秒,初始化前帧,初始化后帧,开始_北京时间,结束_北京时间'.split(','),
          ([r['frame'],r['sign'],CAMS[c],files(CAMS[c],r['frame']).name,stamp[r['idx'],c],rel[r['idx'],c],sec,*r['prev_ids'],r['started'],r['finished']]
           for r in records for c,sec in zip(r['cameras'],r['individual_s'])))
    table(directory/'逐帧耗时.csv','帧号,方向,读图_秒,拟合_秒,总用时_秒,开始_北京时间,结束_北京时间'.split(','),
          ([r['frame'],r['sign'],r['read'],r['edge'],r['wall'],r['started'],r['finished']] for r in records))
    # 实际区间和检验区间在同一进程池并行，两个时间跨度可能重叠。
    if records:
        start=datetime.fromisoformat(min(r['started'] for r in records))
        stop=datetime.fromisoformat(max(r['finished'] for r in records))
        seconds=(stop-start).total_seconds()
    else:
        seconds=0.
    worker_seconds=float(sum(r['wall']for r in records))
    with (directory/'direct.npz').open('xb') as f:
        np.savez(f,frames=FRAMES,signs=np.array([1,-1]),T=t,P=p,body=x,trial=trial,geometry=geometry,target=target,
                 columns=np.array('最小特征值,最大特征值,内点总数,有支持轮廓数,相机数,法向残差中位数,信息权重和,最大正向夹角余弦,可见尾翼相机数,可见主翼相机数'.split(',')),
                 support=counts,scores=scores,samples_per_edge=samples_per_edge,seconds=seconds,combined_seconds=elapsed,worker_seconds=worker_seconds,source=str(path.relative_to(directory.parent)),
                 lines_path=str(shape_path.relative_to(directory.parent)))
    event(directory,'双向原始测量已封存',seconds=seconds,combined_seconds=elapsed,worker_seconds=worker_seconds,records=len(records),profiles=n)
    return directory/'direct.npz'
