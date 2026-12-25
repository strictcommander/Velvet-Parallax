"""四机并发读图、热图测量与同一身份跨帧确认。原图与中间观测都不重采样填空。"""
from replay import detect
from recording import *
from temporal import *
from deliver import export,verify
from coverage_report import score
from heat import infer,read
import torch,struct
from concurrent.futures import ThreadPoolExecutor
from collections import deque
PALETTE=np.arange(256,dtype=np.uint8)
def disk(path):
    # 输入为原采集程序的灰度 BMP，直接读入像素，不做调色板转换。
    started=now();start=perf_counter()
    a=np.fromfile(path,dtype='u1')
    if len(a)!=1078+4096*3000 or struct.unpack_from('<2sI4xIIiiHHI',a)!=(b'BM',len(a),1078,40,4096,3000,1,8,0):
        raise ValueError(f'图像规格不符 {path}')
    if not (a[54:1078].reshape(256,4)[:,:3]==PALETTE[:,None]).all():raise ValueError('非线性灰度表')
    raw=a[1078:].reshape(3000,4096)
    gray=raw[::-1]
    # 4×4 区域求均值后再翻转，避免复制整张大图。灰度拟合仍直接用原图。
    tiny=cv2.resize(raw,(1024,750),interpolation=cv2.INTER_AREA)[::-1]
    return gray,tiny,started,start,perf_counter()
def compare_read():
    for c in CAMS:
        for f in [135,237,450,870]:
            p=files(c,f)
            full,tiny,*_=disk(p)
            a,b=read(p)
            if not (np.array_equal(full,a) and np.array_equal(tiny,b)):
                raise AssertionError(f'读取像素不等价 {p}')
def front(solution,pts):
    if solution is None:
        return np.full((4,4,2),np.nan),np.full((3,4),np.nan),np.full(6,np.nan)
    key,A,e,sens=solution
    return observation(key,pts),A,sens
def match(work,pts,X,T,P,gate):
    start=perf_counter()
    sol=work(pts,X,T,P,gate) if sum(map(len,pts))>=4 else None
    ans=front(sol,pts)
    return ans,start,perf_counter(),now()
def pipeline(log,model,X,T,P,gate,measure,association,lookahead=3):
    stamp,rel=ticks()
    t0=perf_counter()
    detect(model,np.zeros((4,750,1024),np.uint8))
    torch.cuda.synchronize()
    log.update(warmup_seconds=perf_counter()-t0)
    torch.cuda.reset_peak_memory_stats()
    jobs=deque();rows=[];calls=[];raws=[]
    N=len(FRAMES)
    initial=np.full((N,4,4,2),np.nan)
    A=np.full((N,3,4),np.nan)
    S=np.full((N,6),np.nan)
    t0=perf_counter()
    with ThreadPoolExecutor(4) as readpool,ThreadPoolExecutor(4) as edges,ThreadPoolExecutor(1) as geom,(log.out/'measurements.jsonl').open('x') as fp:
        def schedule(i):
            jobs.append([readpool.submit(disk,files(c,int(FRAMES[i]))) for c in CAMS])
        for i in range(lookahead):schedule(i)
        for i,n in enumerate(FRAMES):
            frame=int(n)
            gray,tiny,at,s,b=zip(*(f.result() for f in jobs.popleft()))
            if i+lookahead<N:schedule(i+lookahead)
            t=perf_counter()
            co,gpu,parts=detect(model,tiny)
            u=perf_counter()
            fine=list(edges.map(measure,zip(gray,co)))
            pts=[np.asarray(a,dtype=float).reshape(-1,8) for a in fine]
            v=perf_counter()
            raws.append(pts)
            task=geom.submit(match,association,pts,X,T,P,gate)
            mem=torch.cuda.max_memory_allocated()/2**30
            fp.write(json.dumps(dict(frame=frame,timestamp=stamp[i].tolist(),points=fine,coarse=[z.tolist() for z in co],started=min(at),measured=now()),allow_nan=False)+'\n')
            calls.append((task,min(at),s,b,t,u,v,gpu,parts,mem))
            log.status['completed_images']=4*(i+1)
            if i%16==0 or i==N-1:
                log.update(frame=frame)
                print(now(),'测量',frame,'吞吐',round(4*(i+1)/(perf_counter()-t0),2))
        for i,(task,at,s,b,t,u,v,gpu,parts,mem) in enumerate(calls):
            (initial[i],A[i],S[i]),a,end,ready=task.result()
            duration=end-min(s)
            dr=max(b)-min(s)
            compute=(v-t)+(end-a)
            n=int(FRAMES[i])
            call=log.call('stream',','.join(CAMS),[n]*4,16,dr,gpu,sum(parts),duration,mem,parts)
            call['finished_at']=ready
            for c in range(4):
                log.times.append([CAMS[c],n,(b[c]-s[c])*1000,(u-t)*1000,(end-t)*1000,duration*1000,duration>.08])
            rows.append([n,at,ready,dr,t-max(b),gpu,*parts,u-t,v-u,a-v,end-a,compute,duration,int(np.isfinite(initial[i,:,:,0]).sum())])
    pre=perf_counter()-t0
    graph_start=perf_counter()
    y,poses,sens,summary=finish(raws,initial,A,S,X,T,P,gate)
    finish_clock=now()
    elapsed=perf_counter()-t0
    duration=perf_counter()-graph_start
    save(log.out/'tracks.json',summary)
    np.savez(log.out/'anchors.npz',obs=initial,poses=A,sensitivity=S)
    np.savez(log.out/'association.npz',obs=y,poses=poses,sensitivity=sens,body=X,T=T,P=P,seconds=elapsed)
    for i,row in enumerate(rows):row.extend([int(np.isfinite(y[i,:,:,0]).sum()),finish_clock])
    table(log.art/'分阶段计时.csv','帧号,最早读取_北京时间,本组初报_北京时间,组内读图及缩小_秒,预取排队_秒,传输_秒,特征提取_秒,联合处理_秒,输出头_秒,网络含峰值_秒,灰度测量_秒,几何排队_秒,身份与位姿_秒,各计算阶段合计_秒,读取到本组初报_秒,初报点数,最终有效点数,全段终报_北京时间'.split(','),rows)
    lat=np.array([r[14] for r in rows])
    compute=np.array([r[13] for r in rows])
    status=dict(wall_seconds=elapsed,aggregate_images_per_second=N*4/elapsed,groups_per_second=N/elapsed,recognition_complete=True,
       pre_graph_seconds=pre,graph_seconds=duration,per_group_compute_sum_seconds=float(compute.sum()),
       initial_ready_ms={str(k):float(np.percentile(lat*1000,k)) for k in (50,95,99,100)},
       network_seconds=sum(r['total_seconds'] for r in log.calls),prefetch_groups=lookahead,
       note='从读入首张图至所有观测、跨帧身份和姿态可用，含重叠读盘与计算，不含模型加载、预热、导出。初报包含排队，终报为整段离线结果，不能用吞吐倒数代替延迟。')
    log.update(**status)
    save(log.out/'recognition_complete.json',status)
    log.flush()
    return y,poses,sens
def start(version,measurement,solver,calibration):
    import importlib
    if not version.startswith('v') or not ''.join(version.split('.')[1:]).isdigit() or not version[1:].split('.')[0].isdigit():raise ValueError('版本名')
    with Session(version,'四机连续同点回放',2944) as log:
        with log.stage('load'):
            measure=importlib.import_module(measurement).measure
            associate=importlib.import_module(solver).assign
            calib=Path(calibration)
            d=np.load(calib);T,P=d['T'],d['P']
            X=estimate(T,P,legacy(),validation_frames())
            model=infer(LAB/'work'/'v8_HeatmapCNN')
            save(log.out/'configuration.json',dict(version=version,gate_px=14,measurement=measurement,association=solver,
                calibration=str(calib.resolve().relative_to(ROOT)),template_source='v5 训练块独立三角测量',
                model='v8_HeatmapCNN',timestamp_hz=1000000000,cameras=CAMS,identities=MARKS,model_path='flightlab/work/v8_HeatmapCNN/network.pt',
                scale='第一对相机旧基线参照；米制依赖基线未变假设。',origin='地面胶带内框中心',motion_source='v5非验证时间块相邻帧位移支持域',
                frame_rule='跨帧只传递无冲突的同一身份，所有坐标独立来自当前图像。'))
            np.savez(log.out/'frozen.npz',body=X,T=T,P=P)
        with log.stage('recognition'):
            y,A,S=pipeline(log,model,X,T,P,14.,measure,associate)
        with log.stage('export'):
            export(log,y,A,S,X,T,P)
            log.update(export_complete=True)
        with log.stage('verification'):
            verify(log,y,A)
            q=score(y)
            save(log.out/'quality.json',q)
            verify_sources(log.out,y)
            for k in ['v4_all','v5_all','v1_semi_all']:print(k,q[k])
def verify_sources(folder,y):
    # 每个输出都必须在当前原图的实际量测中恰好出现一次，且不能重复指派。
    points=read_points(folder)
    n=0
    for i,d in enumerate(points):
        for c,a in enumerate(d):
            v=y[i,c]
            ok=np.isfinite(v[:,0])
            uv=v[ok]
            if len(uv)==0:continue
            matching=(uv[:,None]==a[None,:,1:3]).all(-1)
            if np.any(matching.sum(1)!=1) or np.any(matching.sum(0)>1):raise ValueError((i,c,'量测来源或指派重复'))
            n+=len(uv)
    save(folder/'measurement_trace.json',dict(verified=n,generated=0))
if __name__=='__main__':
    if sys.argv[1:]==['verify-read']:compare_read();print('原图与缩小图 32 项一致')
    else:start(*sys.argv[1:])
