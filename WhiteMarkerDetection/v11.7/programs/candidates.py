"""每幅图只作一次热图推理，在原分辨率窗口提取亚像素边缘，再由开发段立体几何建立四孔身份。"""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from time import perf_counter
import json
import subprocess
import cv2
import numpy as np
from tracks import SCRATCH,ROOT,AIR,HEAT,files,validation_frames
from recording import now,save
from independent_query import bootstrap
from matcher import GATE
from landmark_measure import measure
from body import estimate


def prepare_reader(version):
    target=SCRATCH/'area.so'
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(['g++','-std=c++17','-O3','-mavx2','-fPIC','-shared',
                    str(ROOT/'programs'/'area.cpp'),'-o',str(target)],check=True)
    from quarter import file_disk
    return file_disk


def initialize_worker():
    cv2.setNumThreads(1)


def measure_frame(task):
    frame,peaks=task
    t0=perf_counter()
    points=[]
    for c,(cam,lst) in enumerate(zip(AIR,peaks,strict=True)):
        # 规格已由读取器逐幅核实。只把候选窗口拷入连续内存。
        gray=np.memmap(files(cam,frame),dtype=np.uint8,mode='r',offset=1078,shape=(3000,4096))[::-1]
        row=measure((gray,np.asarray(lst,dtype=float).reshape(-1,3)),packed=True)
        rows=np.asarray(row,float).reshape(-1,8)
        points.append(rows)
    return frame,points,perf_counter()-t0,now()


def extract(frames,out,processes,workers,crossfit=False):
    from heat import infer
    from replay import detect
    start=perf_counter()
    reader=prepare_reader('v11.7')
    model=infer((ROOT/HEAT).parent)
    n=len(frames)
    held=validation_frames()
    points=[]
    scheduled=deque()
    running=deque()
    times=[]
    def submit(i):
        tasks=[readers.submit(reader,files(cam,frames[i])) for cam in AIR]
        scheduled.append((i,tasks))
    def collect():
        i,stamp,gpu,call=running.popleft()
        f,group,cpu,finish=call.result()
        if len(points)!=i or f!=frames[i]:
            raise ValueError('候选帧顺序异常')
        points.append(group)
        times.append((gpu,cpu))
        item=dict(frame=int(f),start=stamp,end=finish,candidates=[p.tolist() for p in group],
                  develop=None if crossfit else bool(not held[i]),fold=(int(f)-135)//16%5,network_s=gpu,worker_s=cpu)
        log.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
        if len(points)%100==0:
            print('本轮原图提点',len(points),round(perf_counter()-start,3),flush=True)
    with ThreadPoolExecutor(max_workers=min(4,workers)) as readers,(out/'measurements.jsonl').open('x',encoding='utf8') as log:
        depth=min(3,len(frames))
        for i in range(depth):
            submit(i)
        for i,f in enumerate(frames):
            while running and (len(running)>=workers*3 or running[0][-1].done()):
                collect()
            k,tasks=scheduled.popleft()
            if k!=i:
                raise ValueError('任务顺序异常')
            small,stamps,_,_=zip(*(q.result() for q in tasks))
            if i+depth<n:
                submit(i+depth)
            t=perf_counter()
            peaks,_,_=detect(model,small)
            dt=perf_counter()-t
            call=processes.submit(measure_frame,(f,peaks))
            running.append((i,min(stamps),dt,call))
        while running:
            collect()
    gpu,cpu=np.sum(times,axis=0)
    info=dict(seconds=perf_counter()-start,network_s=float(gpu),cpu_s=float(cpu),
              candidates=sum(len(view) for group in points for view in group),
              note='墙钟含编译、模型加载、预取、全段候选定位和原图边缘测量。各进程耗时不可相加为墙钟。')
    save(out/'detection.json',info)
    print('全段原图候选',info,flush=True)
    return points


def initialize(out,frames,T,P,points,held):
    start=perf_counter()
    seeds,stereo=bootstrap(points,T,P,~held,GATE)
    with (out/'initialization.npz').open('xb') as fp:
        np.savez(fp,frames=frames,excluded=held,initial=seeds)
    print('开发段同名四孔',stereo,flush=True)
    X=estimate(T,P,seeds,held)
    motion=np.linalg.norm(np.diff(seeds,axis=0),axis=-1)
    if not np.isfinite(motion).any() or not np.isfinite(X).all():
        raise ValueError('本轮原图不能独立确定构型或相邻运动范围')
    limit=float(np.nanmax(motion))
    save(out/'initialization.json',dict(seconds=perf_counter()-start,motion_px=limit,body=X.tolist(),
         observations=int(np.isfinite(seeds[...,0]).sum()),stereo=stereo,source='仅开发时段，多视角实测白孔交会及唯一三维几何定名',
         note='全段候选检测计入 detection.json，本项只计立体四孔求解、构型和相邻运动范围。'))
    return X,limit
