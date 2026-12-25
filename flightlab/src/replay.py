"""四路回放和完整测时。以四张同一时刻的原图为一组。"""
from recording import *
from associate import *
from measure import read,measure
from heat import infer
from concurrent.futures import ThreadPoolExecutor
import torch
from torch.nn import functional as F
@torch.inference_mode()
def detect(model,small):
    x=np.stack(small)
    t=torch.cuda.Event(enable_timing=True)
    events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
    t.record()
    x=torch.from_numpy(x).cuda()[:,None].float()/255.
    x=x.contiguous(memory_format=torch.channels_last)
    events[0].record()
    with torch.autocast('cuda',dtype=torch.float16):
        for i,layer in enumerate(model):
            x=layer(x)
            if i==3:events[1].record()
            if i==7:events[2].record()
        h=x.sigmoid().float()
    events[3].record()
    mask=(h==F.max_pool2d(h,3,1,1))&(h>=.12)
    b,_,v,u=mask.nonzero().T
    ans=torch.stack((b,u*16+1.5,v*16+1.5,h[b,0,v,u]),dim=1).cpu().numpy()
    return [ans[ans[:,0]==i,1:] for i in range(len(small))],t.elapsed_time(events[0])/1000,[a.elapsed_time(b)/1000 for a,b in zip(events,events[1:])]
def readtimed(f):
    t=perf_counter()
    g,x=read(f)
    return g,x,(perf_counter()-t)*1000
def infer_row(frame,group,model,pool):
    gray,small,dr=zip(*group)
    t=perf_counter()
    co,transfer,parts=detect(model,small)
    net=perf_counter()
    fine=list(pool.map(measure,zip(gray,co)))
    end=perf_counter()
    return fine,co,dr,[transfer,parts,net-t,end-net]
def choose(frame,X,T,P,gate):
    return assign(frame,X,T,P,gate)
def replay(log,model,X,T,P,gate):
    ts,rel=ticks()
    obs=np.full((len(FRAMES),4,4,2),np.nan)
    poses=np.full((len(FRAMES),3,4),np.nan)
    sensitivity=np.full((len(FRAMES),6),np.nan)
    ref=np.zeros((4,750,1024),np.uint8)
    t0=perf_counter()
    detect(model,ref)
    torch.cuda.synchronize()
    log.update(warmup_seconds=perf_counter()-t0)
    torch.cuda.reset_peak_memory_stats()
    per=[];wall_start=perf_counter()
    with ThreadPoolExecutor(4) as pool,(log.out/'measurements.jsonl').open('x') as fp:
        for i,k in enumerate(FRAMES):
            frame=int(k)
            clock=now()
            start=perf_counter()
            group=list(pool.map(readtimed,[files(c,frame) for c in CAMS]))
            loaded=perf_counter()
            fine,co,dr,(transfer,parts,net,edge)=infer_row(frame,group,model,pool)
            pts=[np.array(x,dtype=float).reshape(-1,8) for x in fine]
            t=perf_counter()
            sol=choose(pts,X,T,P,gate) if sum(map(len,pts))>=4 else None
            if sol is not None:
                key,poses[i],e,sensitivity[i]=sol
                obs[i]=observation(key,pts)
            finish=perf_counter()
            readtime=loaded-start
            ready=finish-start
            per.append([frame,clock,now(),readtime,transfer,*parts,net,edge,finish-t,finish-loaded,ready,int(np.isfinite(obs[i,:,:,0]).sum())])
            log.call('quad',','.join(CAMS),[frame]*4,16,readtime,transfer,sum(parts),ready,torch.cuda.max_memory_allocated()/2**30,parts)
            for c in range(4):
                log.times.append([CAMS[c],frame,dr[c],net*1000,1000*(finish-loaded),ready*1000,ready>.08])
            fp.write(json.dumps(dict(frame=frame,points=fine,coarse=[q.tolist() for q in co],timestamp=ts[i].tolist(),started=clock,finished=per[-1][2]),allow_nan=False)+'\n')
            log.status['completed_images']=(i+1)*4
            if i%8==0 or i==len(FRAMES)-1:
                log.update(frame=frame,last_record_ready_ms=ready*1000)
                print(now(),'frame',frame,'images',(i+1)*4,'ready_ms',round(ready*1000,3),flush=True)
    wall=perf_counter()-wall_start
    dt=np.array([a[-3:-1] for a in per])
    status=dict(wall_seconds=wall,aggregate_images_per_second=4*len(FRAMES)/wall,recognition_complete=True,
                record_ready_ms={str(k):float(np.percentile(dt[:,1]*1000,k)) for k in (50,95,99,100)},
                compute_seconds=float(dt[:,0].sum()),compute_only_fps=float(4*len(FRAMES)/dt[:,0].sum()),
                input_ready_timing='四张原图读完并缩小后至输出当帧实测与姿态。读图和缩小耗时另计。')
    log.update(**status)
    save(log.out/'recognition_complete.json',status)
    table(log.art/'分阶段计时.csv','帧号,处理开始_北京时间,坐标就绪_北京时间,读图及缩小_秒,传输_秒,特征提取_秒,联合处理_秒,输出头_秒,网络含峰值_秒,灰度测量_秒,身份与位姿_秒,读取后计算_秒,整组就绪_秒,有效点数'.split(','),per)
    log.flush()
    np.savez(log.out/'association.npz',obs=obs,poses=poses,sensitivity=sensitivity,body=X,T=T,P=P,seconds=wall)
    return obs,poses,sensitivity
def start():
    import eval_marks
    version='v8_HeatmapCNN'
    with Session(version,'四视角正式回放',2944) as log:
        with log.stage('load'):
            source=LAB/'work'/'base.npz'
            g=np.load(source)
            T,P=g['T'],g['P']
            X=estimate(T,P,legacy(),validation_frames())
            model=infer(LAB/'work'/version)
            save(log.out/'configuration.json',dict(version=version,gate_px=14,template_source='v5标定时间段',reference_is_ground_truth=False,
                 origin='地面胶带内框中心',scale='11月18日同名主机双相机基线参照，非当日独立尺寸测量',
                 model='HeatmapCNN',timestamp_hz=1000000000,cameras=CAMS,identities=MARKS,raw_to_world='X_camera=R*X_world+t'))
            np.savez(log.out/'frozen.npz',body=X,T=T,P=P)
        with log.stage('recognition'):
            y,pose,sensitivity=replay(log,model,X,T,P,14.)
        with log.stage('export'):
            from deliver import export
            export(log,y,pose,sensitivity,X,T,P)
            log.update(export_complete=True)
        with log.stage('verification'):
            from deliver import verify
            verify(log,y,pose)
            save(log.out/'quality.json',eval_marks.validation(y))
if __name__=='__main__': start()
