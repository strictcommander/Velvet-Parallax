"""四机固定参与的双面轮廓测量。双向初值、逐帧拟合、可见性与复核门限沿用既有版本。"""
from back_pose import (np,sys,time,Path,ThreadPoolExecutor,ROOT,LAB,WORK,CAMS,FRAMES,FIRST,LINES,BLIND,GAPS,
                       source,newrun,event,table,ticks,files,save,now,read,pack,anchors,masks,blind_mask,
                       validation_frames,step,delta,fit_frame,conditioning,select,report,finite_stats)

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

def measure(directory,intervals,data,shape,shape_path,label):
    # 仅开放界外姿态用于给出两个初值，待测区和预留区所有标记点观测均不传给估计函数。
    t,p,c,x,poses,_,path=data
    reference=poses.copy()
    target=masks(intervals)
    reference[target|blind_mask()]=np.nan
    stamp,rel=ticks()
    masked=(t,p,c,reference,rel.mean(1))
    event(directory,'原图逐帧拟合开始',mode=label,source=str(path.relative_to(LAB)),shape=str(shape_path.relative_to(LAB)),intervals=intervals)
    samples_per_edge=shape[0].shape[1]
    clock=time.perf_counter()
    records=[]
    with ThreadPoolExecutor(3) as pool:
        for a,b in intervals:
            for sign in (1,-1):
                rec=run_interval((a,b),sign,masked,shape,pool)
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
                 support=counts,scores=scores,samples_per_edge=samples_per_edge,seconds=seconds,source=str(path.relative_to(LAB)),
                 lines_path=str(shape_path.relative_to(LAB)))
    event(directory,'双向原始测量已封存',seconds=seconds,records=len(records),profiles=n)
    return directory/'direct.npz'


def compare_images(folder,result,observations):
    # 不把同一相机上的轮廓与白点称为不同摄像机的独立复核。
    candidates=result['candidate_direction']!=0
    visible=np.isfinite(observations[...,0])&candidates[:,None,None]
    sealed=np.load(folder/'evidence.npz')
    raw=sealed['raw']
    offset=sealed['offsets']
    distances=np.full(visible.shape,np.nan)
    for i in np.flatnonzero(visible.any((1,2))):
        sign=0 if result['candidate_direction'][i]==1 else 1
        a,b=offset[sign,i]
        rows=raw[a:b]
        for c in np.flatnonzero(visible[i].any(1)):
            pixels=rows[(rows[:,0]==c)&(rows[:,12]==1),10:12]
            points=observations[i,c,visible[i,c]]
            if len(pixels):
                distances[i,c,visible[i,c]]=np.min(np.linalg.norm(pixels[None]-points[:,None],axis=-1),axis=1)
    result.update(white_same_camera=visible,white_nearest_edge_px=distances)
    stats={}
    for name,q in [('全部',candidates),('通过',result['valid'])]:
        seen=visible[q]
        near=distances[q]
        stats[name]=dict(frames=int(q.sum()),white_points=int(seen.sum()),white_images=int(seen.any(-1).sum()),
            images_used_by_solver=int(seen.any(-1).sum()),
            white_images_with_contour_inliers=int(np.isfinite(near).any(-1).sum()),nearest_edge_px=finite_stats(near))
    save(folder/'相机重合.json',stats)
    print(stats,flush=True)


def main():
    import argparse,shlex
    p=argparse.ArgumentParser(description='在四路原图上测量双面轮廓姿态')
    p.add_argument('mode',choices=['blind','gaps'])
    p.add_argument('shape',type=Path,help='双面轮廓标定结果 lines.npz')
    p.add_argument('--validation',type=Path,help='留出复核生成的 back_poses.npz')
    args=p.parse_args()
    path=args.shape.resolve(strict=True)
    if not path.is_relative_to(WORK):raise ValueError('轮廓标定文件路径不符')
    shape=pack(path)
    calibration=np.load(path)
    keys=calibration['keys']
    if np.any((blind_mask()|validation_frames())[keys[:,0]-FIRST]):raise ValueError('标定中存在预留时段')
    data=source()
    intervals=dict(blind=BLIND,gaps=GAPS)[args.mode]
    if args.mode=='gaps':
        if not np.array_equal(masks(GAPS),~np.isfinite(data[4][:,0,0])):raise ValueError('待测范围与正面姿态空缺不一致')
        if args.validation is None:raise ValueError('请提供先前的预留复核数据')
        validation=args.validation.resolve(strict=True)
        if not validation.is_relative_to(WORK):raise ValueError('验证文件路径不符')
        verified=np.load(validation)
        if str(verified['full_model'])!='v10.1' or str(verified['full_shape'])!=str(path.relative_to(LAB)):
            raise ValueError('形状文件或相机集合与留出复核不匹配')
        if not np.array_equal(verified['target'],blind_mask()):raise ValueError('留出时段不完整')
    else:validation=None
    label={'blind':'v10.1_四机留出','gaps':'v10.1_四机空缺段'}[args.mode]
    directory=newrun(label)
    cmd='cd '+shlex.quote(str(ROOT))+' && source flightlab/work/team_queue.sh && run '+shlex.join(sys.argv)
    event(directory,'任务开始',command=cmd)
    direct=measure(directory,intervals,data,shape,path,args.mode)
    selection=select(direct)
    selection.update(full_model='v10.1',full_shape=str(path.relative_to(LAB)))
    compare_images(directory,selection,data[5])
    report(directory,selection,args.mode,cmd,validation)
if __name__=='__main__':main()
