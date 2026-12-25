"""v8.3 与 v8.4。四路热图在 GPU 上成批提取，原图测量及几何求解跨进程并行。"""
from stream import *
from queue import SimpleQueue
import contextlib
@contextlib.contextmanager
def workers(log,n,gate):
    # 各进程独占管道。只发热图峰，不传完整原图；坐标、轮廓和几何结果逐帧核对。
    active=SimpleQueue()
    tasks=[]
    workfile=Path(__file__).with_name('worker.py')
    try:
        for k in range(n):
            p=subprocess.Popen([sys.executable,'-Bu',str(workfile),str(log.out/'frozen.npz'),str(gate),'exact' if log.version in ('v8.6','v8.7') else 'classic'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=sys.stderr,text=True,bufsize=1)
            tasks.append(p)
        for p in tasks:
            if p.stdout.readline().strip()!='ready':raise RuntimeError('测量进程未启动')
            active.put(p)
        def dispatch(frame,co):
            p=active.get()
            try:
                payload=json.dumps([frame,co],allow_nan=False,separators=(',',':'))
                p.stdin.write(payload+'\n');p.stdin.flush()
                line=p.stdout.readline()
                if not line:raise RuntimeError('测量进程意外退出')
                item=json.loads(line)
                if item[0]!=frame:raise ValueError('帧序错位')
                return item
            finally:active.put(p)
        yield dispatch
    finally:
        for p in tasks:p.stdin.close()
        codes=[p.wait() for p in tasks]
        for p in tasks:p.stdout.close()
        if any(codes):raise ChildProcessError(codes)
@contextlib.contextmanager
def camera_split(log,n,gate):
    with workers(log,n,gate) as invoke,ThreadPoolExecutor(max_workers=n) as pool:
        def dispatch(frame,co):
            if len(co)!=len(CAMS):raise ValueError('输入需要四路相机')
            tasks=[pool.submit(invoke,frame,dict(kind='measure',i=i,peaks=p)) for i,p in enumerate(co)]
            result=[q.result() for q in tasks]
            if [x[1] for x in result]!=list(range(4)):raise ValueError('相机顺序错误')
            start=min(x[3] for x in result)
            middle=max(x[4] for x in result)
            fine=[x[2] for x in result]
            _,check,answer,t0,t1,end,ready=invoke(frame,dict(kind='assign',points=fine))
            if check!=fine:raise ValueError('进程通信中观测数据不一致')
            return frame,fine,answer,start,middle,end,ready
        yield dispatch
def pipeline_parallel(log,model,X,T,P,gate,reader,dispatch,parallel=6,ahead=2,processes=None):
    stamp,relative=ticks()
    N=len(FRAMES)
    initial=np.full((N,4,4,2),np.nan);A=np.full((N,3,4),np.nan);S=np.full((N,6),np.nan)
    records=[];points=[];per=[]
    pending=deque();jobs=deque()
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=4) as diskpool,ThreadPoolExecutor(max_workers=parallel) as cpu,(log.out/'measurements.jsonl').open('x') as fp:
        def prepare(i):
            jobs.append([diskpool.submit(reader,files(c,int(FRAMES[i]))) for c in CAMS])
        def flush():
            i,call,co,at,s,b,t,u,gpu,parts,mem=pending.popleft()
            n,fine,answer,a,e,end,ready=call.result()
            assert n==int(FRAMES[i]) and i==len(points)
            ps=[np.asarray(q,dtype=float).reshape(-1,8) for q in fine]
            if answer is not None:
                key,A[i],S[i]=answer
                initial[i]=observation(key,ps)
            points.append(ps)
            latency=end-min(s)
            dr=max(b)-min(s)
            budget=(u-t)+(end-a)
            row=log.call('parallel',','.join(CAMS),[n]*4,16,dr,gpu,sum(parts),latency,mem,parts)
            row['finished_at']=ready
            for c in range(4):
                log.times.append([CAMS[c],n,(b[c]-s[c])*1000,(u-t)*1000,(end-t)*1000,latency*1000,latency>.08])
            per.append([n,at,ready,dr,t-max(b),gpu,*parts,u-t,a-u,e-a,end-e,budget,latency,int(np.isfinite(initial[i,:,:,0]).sum())])
            fp.write(json.dumps(dict(frame=n,points=fine,coarse=co,timestamp=stamp[i].tolist(),started=at,finished=ready),allow_nan=False,separators=(',',':'))+'\n')
            log.status['completed_images']=(i+1)*4
            if (i+1)%32==0 or i==N-1:
                log.update(frame=n,last_record_ready_ms=latency*1000)
                print(now(),n,round(4*(i+1)/(perf_counter()-start),3),flush=True)
        for i in range(ahead):prepare(i)
        for i,n in enumerate(FRAMES):
            while pending and (len(pending)>=parallel+1 or pending[0][1].done()):flush()
            tiny,at,s,b=zip(*(task.result() for task in jobs.popleft()))
            if i+ahead<N:prepare(i+ahead)
            t=perf_counter()
            co,gpu,parts=detect(model,tiny)
            co=[q.tolist() for q in co]
            u=perf_counter()
            call=cpu.submit(dispatch,int(n),co)
            pending.append((i,call,co,min(at),s,b,t,u,gpu,parts,torch.cuda.max_memory_allocated()/2**30))
        while pending:flush()
    middle=perf_counter()
    y,poses,sens,meta=finish(points,initial,A,S,X,T,P,gate)
    end=perf_counter()
    elapsed=end-start
    ready=now()
    for i,row in enumerate(per):row.extend([int(np.isfinite(y[i,:,:,0]).sum()),ready])
    table(log.art/'分阶段计时.csv','帧号,最早读取_北京时间,本组初报_北京时间,组内读图及缩小_秒,预取排队_秒,传输_秒,特征提取_秒,联合处理_秒,输出头_秒,网络含峰值_秒,进程排队_秒,四机灰度测量跨度_秒,身份与位姿含通信等待_秒,网络及测量解算跨度之和_秒,读取到本组初报_秒,初报点数,最终有效点数,全段终报_北京时间'.split(','),per)
    save(log.out/'tracks.json',meta)
    np.savez(log.out/'anchors.npz',obs=initial,poses=A,sensitivity=S)
    np.savez(log.out/'association.npz',obs=y,poses=poses,sensitivity=sens,body=X,T=T,P=P,seconds=elapsed)
    lat=np.array([r[14] for r in per])
    status=dict(wall_seconds=elapsed,aggregate_images_per_second=N*4/elapsed,groups_per_second=N/elapsed,recognition_complete=True,
                pre_graph_seconds=middle-start,graph_seconds=end-middle,per_group_compute_sum_seconds=sum(r[13] for r in per),
                initial_ready_ms={str(k):float(np.percentile(lat*1000,k)) for k in (50,95,99,100)},
                network_seconds=sum(r['total_seconds'] for r in log.calls),prefetch_groups=ahead,processes=parallel if processes is None else processes,max_pending_groups=parallel+1,
                note='含读取、传输、网络、原图测量、物理身份、位姿和跨帧确认。预热及导出另计。初报含排队，终报在整段视频后产生。')
    log.update(**status)
    save(log.out/'recognition_complete.json',status)
    log.flush()
    return y,poses,sens
def short_read(path):
    _,small,at,s,b=disk(path)
    return small.copy(),at,s,b
def run_offline(version,calibration,n=6,groups=4,prefetch=2):
    if version not in ('v8.3','v8.4','v8.7'):raise ValueError('并行程序版本无效')
    if n<1 or groups<1 or not 1<=prefetch<=len(FRAMES):raise ValueError('并行数必须为正')
    split=version in ('v8.4','v8.7')
    if split:
        from quarter import file_disk
        reader,mode,depth,ahead=file_disk,camera_split,groups,prefetch
    else:
        reader,mode,depth,ahead=short_read,workers,n,2
    with Session(version,'并行四机回放',2944) as log:
        with log.stage('load'):
            d=np.load(calibration)
            X,T,P=estimate(d['T'],d['P'],legacy(),validation_frames()),d['T'],d['P']
            model=infer(LAB/'work'/'v8_HeatmapCNN')
            save(log.out/'configuration.json',dict(version=version,gate_px=14,measurement='landmark_measure',association='fast_assign',
               calibration=str(Path(calibration).resolve().relative_to(ROOT)),model='v8_HeatmapCNN',timestamp_hz=1000000000,cameras=CAMS,
               identities=MARKS,processes=n,parallel_groups=depth,prefetch=ahead,layout=mode.__name__,reader=reader.__name__,scale='首对相机历史基线',origin='地面胶带内框中心',template_source='v5训练块三角测量'))
            np.savez(log.out/'frozen.npz',body=X,T=T,P=P)
            detect(model,np.zeros((4,750,1024),np.uint8))
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        with mode(log,n,14.) as send:
            with log.stage('recognition'):
                y,A,S=pipeline_parallel(log,model,X,T,P,14.,reader,send,depth,ahead,n)
        with log.stage('export'):
            export(log,y,A,S,X,T,P)
            log.update(export_complete=True)
        with log.stage('verification'):
            verify(log,y,A)
            verify_sources(log.out,y)
            q=score(y)
            save(log.out/'quality.json',q)
            for k in ['v4_all','v5_all','v1_semi_all']:print(k,q[k])
if __name__=='__main__':run_offline(sys.argv[1],sys.argv[2],int(sys.argv[3]),*map(int,sys.argv[4:]))
