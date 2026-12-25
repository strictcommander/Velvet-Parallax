"""v8.5。按原相机时间间隔释放帧组，使用过去和当前帧，输出后不回改。"""
from parallel import *
from quarter import file_disk
from causal import Forward
from body import angles
from queue import Queue
import threading
def replay_ordered(log,model,X,T,P,send,pace,*,history=None):
    stamp,rel=ticks()
    freq=timing()
    inputs=Queue()
    n=len(FRAMES)
    y=np.full((n,4,4,2),np.nan)
    A=np.full((n,3,4),np.nan)
    S=np.full((n,6),np.nan)
    if history is None:history=Forward(X,T,P,14.)
    stages=[]
    capacity=threading.BoundedSemaphore(12)
    cancel=threading.Event()
    def acquire(i):
        return [pool.submit(file_disk,files(cam,int(FRAMES[i]))) for cam in CAMS]
    def producer():
        # 保留每组真实到达时间与排队时间，不跳帧。
        try:
            for i,t in enumerate(freq):
                when=origin+float(t) if pace else perf_counter()
                left=when-perf_counter()
                if left>0:time.sleep(left)
                while not capacity.acquire(timeout=.1):
                    if cancel.is_set():return
                if cancel.is_set():return
                inputs.put((i,when,now(),acquire(i)))
        finally:inputs.put(None)
    def publish(i,when,slot,at,s,b,t,u,transfer,parts,mem,co,work):
        f,fine,ans,first,edge,stop,cpu_time=work.result()
        if f!=FRAMES[i] or i!=len(stages):raise ValueError('异步结果顺序错误')
        obs=np.full((4,4,2),np.nan)
        ps=[np.asarray(raw,float).reshape(-1,8) for raw in fine]
        if ans is not None:
            key,A[i],S[i]=ans
            obs=observation(key,ps)
        y[i],A[i],S[i]=history.feed(f,ps,obs,A[i],S[i])
        valid=np.isfinite(y[i,:,:,0])
        solved=np.isfinite(A[i,0,0])
        pts=[[int(c),int(k),*y[i,c,k].tolist()] for c,k in np.argwhere(valid)]
        event=dict(frame=f,stamps=stamp[i].tolist(),xy=pts,
                 position_m=A[i,:,3].tolist() if solved else None,angles_deg=angles(A[i]).tolist() if solved else None,
                 time_s=float(freq[i]),processed_at=now())
        ready.write(json.dumps(event,allow_nan=False,separators=(',',':'))+'\n')
        ready.flush()
        end=perf_counter()
        iso=now()
        capacity.release()
        lag=end-when
        row=log.call('live',','.join(CAMS),[f]*4,16,max(b)-min(s),transfer,sum(parts),lag,mem,parts)
        row['finished_at']=iso
        for c in range(4):log.times.append([CAMS[c],f,(b[c]-s[c])*1000,(u-t)*1000,(end-t)*1000,lag*1000,lag>.08])
        stages.append([f,slot,min(at),iso,min(s)-when,max(b)-min(s),t-max(b),transfer,*parts,u-t,first-u,edge-first,
                       stop-edge,end-stop,lag,float(freq[i]),int(valid.sum()),int(solved)])
        full.write(json.dumps(dict(frame=f,points=fine,coarse=co,timestamp=stamp[i].tolist(),started=min(at),finished=iso),
                     allow_nan=False,separators=(',',':'))+'\n')
        if (i+1)%32==0 or i==n-1:
            log.update(frame=f,completed_images=(i+1)*4,last_record_ready_ms=lag*1000)
            print(iso,f,round(lag*1000,3),flush=True)
    with (log.out/'measurements.jsonl').open('x') as full,(log.art/'在线输出.jsonl').open('x') as ready,\
         ThreadPoolExecutor(4) as pool,ThreadPoolExecutor(1) as src,ThreadPoolExecutor(4) as cpu,ThreadPoolExecutor(1) as sink:
        origin=perf_counter()
        source=src.submit(producer)
        published=deque()
        try:
            while (item:=inputs.get()) is not None:
                i,when,slot,jobs=item
                while published and (published[0].done() or len(published)>=6):published.popleft().result()
                small,at,s,b=zip(*(q.result() for q in jobs))
                t=perf_counter()
                co,transfer,parts=detect(model,small)
                co=[a.tolist() for a in co]
                u=perf_counter()
                work=cpu.submit(send,int(FRAMES[i]),co)
                published.append(sink.submit(publish,i,when,slot,at,s,b,t,u,transfer,parts,torch.cuda.max_memory_allocated()/2**30,co,work))
            source.result()
            for future in published:future.result()
        finally:cancel.set()
        wall=perf_counter()-origin
    if not (len(stages)==history.groups==n):raise ValueError('接收与输出数量不一致')
    times=np.array([r[16] for r in stages])
    stats_ms={str(k):float(np.percentile(times*1000,k)) for k in [50,90,95,99,100]}
    status=dict(wall_seconds=wall,aggregate_images_per_second=4*n/wall,groups_per_second=n/wall,
              playback_at_original_rate=pace,no_future_frames=True,record_ready_ms=stats_ms,
              under_40_ms=int((times<=.04).sum()),under_80_ms=int((times<=.08).sum()),total_groups=n,
              recognition_complete=True,linked=history.added,conflicts=history.conflicts,changed_frames=history.updated,
              motion_px=history.limit,source_duration_s=float(freq[-1]),
              note='按设备时钟间隔进行磁盘回放。延迟从计划可读时刻计至该行写出并刷新缓冲区。未连接现场相机。')
    log.update(**status)
    table(log.art/'分阶段计时.csv','帧号,释放_北京时间,最早读图_北京时间,输出_北京时间,排队到读图_秒,读图_秒,等待网络_秒,传输_秒,网络特征_秒,联合处理_秒,网络头_秒,网络含峰值_秒,等待原图测量_秒,灰度测量跨度_秒,身份及姿态含调度_秒,有序关联到输出_秒,可用到输出_秒,采集相对时间_秒,观测点数,有姿态'.split(','),stages)
    save(log.out/'recognition_complete.json',status)
    np.savez(log.out/'association.npz',obs=y,poses=A,sensitivity=S,body=X,T=T,P=P,seconds=wall)
    log.flush()
    print('timing',wall,stats_ms,status['under_80_ms'])
    return y,A,S
def live(calibration,n,version='v8.5'):
    if version not in ('v8.5','v8.6'):raise ValueError('版本格式')
    with Session(version,'原速逐帧回放',2944) as log:
        with log.stage('load'):
            d=np.load(calibration)
            P=d['P'];T=d['T'];X=estimate(T,P,legacy(),validation_frames())
            model=infer(LAB/'work'/'v8_HeatmapCNN')
            detect(model,np.zeros((4,750,1024),np.uint8))
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            save(log.out/'configuration.json',dict(version=version,model='v8_HeatmapCNN',processes=n,causal=True,
                calibration=str(Path(calibration).resolve().relative_to(ROOT)),cameras=CAMS,identities=MARKS,gate_px=14,
                timestamp_hz=10**9,raw_format='frame, stamps, xy=[[camera,identity,x,y]], position_m, angles_deg=[roll,pitch,yaw]'))
            np.savez(log.out/'frozen.npz',body=X,T=T,P=P)
        with camera_split(log,n,14.) as send,log.stage('recognition'):
            y,A,S=replay_ordered(log,model,X,T,P,send,True)
        with log.stage('export'):
            export(log,y,A,S,X,T,P)
            log.update(export_complete=True)
        with log.stage('verification'):
            verify(log,y,A)
            verify_sources(log.out,y)
            with (log.art/'在线输出.jsonl').open() as fp:
                for i,(frame,line) in enumerate(zip(FRAMES,fp,strict=True)):
                    event=json.loads(line)
                    if event['frame']!=frame:raise ValueError('逐帧输出错位')
                    xy=np.full((4,4,2),np.nan)
                    for c,k,x,z in event['xy']:xy[c,k]=[x,z]
                    np.testing.assert_array_equal(xy,y[i])
                    if event['position_m'] is None:assert not np.isfinite(A[i]).any()
                    else:
                        np.testing.assert_array_equal(A[i,:,3],event['position_m'])
                        np.testing.assert_allclose(angles(A[i]),event['angles_deg'])
            q=score(y);save(log.out/'quality.json',q)
            print('verified',len(FRAMES),int(np.isfinite(y[...,0]).sum()))
if __name__=='__main__':live(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
