"""无已知布局的亮孔测量入口。适用于已独立标定的静止机位和逐帧同步的灰度原图。"""
import argparse
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import shutil
import time
import cv2
import numpy as np
import radiance
from calibration_io import now,save,calibration
from source import inventory,real_file
from field_calibration import scene,load_landmarks,centers
from camera_geometry import verify_lens
from circles import simultaneous,rows_to_obs,solve_optic,project_held
from outputs import export

# 原始外参只用于寻找同时满足圆几何的独立初始交会。正式交会重新从候选估计，使用原图一像素尺度。
INITIAL_GATE=14.
FINAL_GATE=1.
MIN_SUPPORT=3
cv2.setNumThreads(1)

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--camera-source',type=Path,required=True)
    p.add_argument('--landmarks',type=Path,required=True)
    p.add_argument('--output-root',type=Path)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--cameras',nargs='+')
    p.add_argument('--first',type=int)
    p.add_argument('--last',type=int)
    p.add_argument('--fold',type=int,default=2,choices=range(5))
    p.add_argument('--check',action='store_true')
    p.add_argument('--crossfit-five',action='store_true')
    a=p.parse_args()
    if a.workers<1:
        p.error('进程数须为正')
    if not a.check and not a.output_root:
        p.error('必须提供已新建的空输出目录')
    return a

@contextmanager
def step(out,name):
    t=time.perf_counter()
    begin=now()
    print(begin,name,flush=True)
    yield
    entry=dict(stage=name,started=begin,finished=now(),seconds=time.perf_counter()-t)
    with (out/'stages.jsonl').open('a',encoding='utf8') as stream:
        stream.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+'\n')

def calibrating(job):
    i,data,T,P=job
    groups,reason,meta=simultaneous(data,T,P,INITIAL_GATE,MIN_SUPPORT)
    ids=[g['nodes'] for g in groups]
    x=rows_to_obs(ids,data,len(P))
    rows=np.full(x.shape[:2],-1,np.int64)
    for k,g in enumerate(ids):
        for j in g:
            item=data[j]
            rows[k,item['camera']]=item['row']
    return i,x,rows,dict(frame_index=i,counts=meta,status=reason)

def solve_field(frames,held,out,workers,sizes,T,P,landmarks,moving,data):
    jobs=((int(i),data[i],T,P) for i in np.flatnonzero(~held))
    pixel=[];support=[];ids=[]
    with (out/'校准来源.jsonl').open('x',encoding='utf8') as log,ProcessPoolExecutor(workers) as pool:
        for i,x,r,meta in pool.map(calibrating,jobs,chunksize=2):
            if held[i]:
                raise ArithmeticError('留出观测进入标定')
            if len(x):
                pixel.append(x)
                support.append(r)
                ids.extend([i]*len(x))
            log.write(json.dumps(meta,ensure_ascii=False,allow_nan=False)+'\n')
    if not pixel:
        raise ValueError('没有至少三机独立互证的圆，无法进行亮孔联合标定')
    joined=np.concatenate(pixel)
    rows=np.concatenate(support)
    if not np.array_equal(np.isfinite(joined[...,0]),rows>=0):
        raise ArithmeticError('校准支撑与原像点不同')
    t,p,r=solve_optic(T,P,landmarks,moving,joined,sizes)
    with (out/'camera_models.npz').open('xb') as fp:
        np.savez(fp,T=t,P=p,T_static=T,P_static=P,frames=frames,held=held,turned=np.asarray(moving,np.int64),
                 anchors=landmarks,training_index=np.asarray(ids,np.int64),training_pixels=joined,training_rows=rows)
    save(out/'联合标定.json',dict(n_groups=len(joined),images=int((rows>=0).sum()),frames=len(set(ids)),
        source='仅取开发时段的独立圆组。各组有至少三机直接观测，不指定大小、布局、编号或运动模式。',solver=r))
    return t,p

def matching(job):
    i,data,T,P,check=job
    groups,states,stats=simultaneous(data,T,P,FINAL_GATE)
    for g in groups:
        g['rows']=[data[k]['row'] for k in g['nodes']]
    predicted=[]
    if check:
        for c in range(len(P)):
            # 对侧对应搜索前移除待核相机的全部候选，未借用全机图或时间链接。
            sub=[r for r in data if r['camera']!=c]
            result,flags,count=simultaneous(sub,T,P,FINAL_GATE)
            rows=[]
            for keys,pred,xyz in project_held(result,T,P,c):
                if any(sub[k]['camera']==c for k in keys):
                    raise ArithmeticError('留机估计引用了目标机观测')
                rows.append(dict(measurements=[sub[k]['row'] for k in keys],xyz=xyz,projection=pred))
            predicted.append(dict(excluded=c,source_rows=[r['row'] for r in sub],status=flags,
                                  target_rows=[r['row'] for r in data if r['camera']==c],groups=rows,counts=count))
    return i,groups,states,stats,predicted

def measure_all(out,workers,T,P,frames,held,data):
    tasks=((i,rows,T,P,bool(held[i])) for i,rows in enumerate(data))
    records=[];labels=[];k=0
    with (out/'匿名留机.jsonl').open('x',encoding='utf8') as withheld, \
         (out/'逐帧交会.jsonl').open('x',encoding='utf8') as report,ProcessPoolExecutor(workers) as pool:
        for i,groups,states,stats,checks in pool.map(matching,tasks,chunksize=2):
            if i!=len(records):
                raise ArithmeticError('逐帧交会顺序异常')
            for g in groups:
                g['group']=k
                k+=1
            records.append(groups)
            labels.append(states)
            report.write(json.dumps(dict(frame=int(frames[i]),counts=stats),ensure_ascii=False)+'\n')
            if held[i]:
                if len(checks)!=len(T):
                    raise ArithmeticError('留出相机未查全')
                withheld.write(json.dumps(dict(frame=int(frames[i]),checks=checks),ensure_ascii=False,allow_nan=False)+'\n')
    return records,labels

def run(a):
    t0=time.perf_counter()
    root,names,frames,ticks=inventory(a.input,a.cameras,a.first,a.last)
    held=((frames-frames[0])//16)%5==a.fold
    original=calibration(real_file(a.camera_source),names)
    T,P=original.compact()
    _,_,cfg=load_landmarks(real_file(a.landmarks),names,original.size)
    fixed=centers(T)[~np.isin(names,cfg['reoriented'])]
    if len(fixed)<3 or np.linalg.matrix_rank(fixed-fixed.mean(0))<2:
        raise ValueError('需要至少三个不共线的固定光心')
    if (~held).sum()<2:
        raise ValueError('没有两次开发曝光')
    if shutil.which('g++') is None:
        raise FileNotFoundError('缺少支持 C++17 的 g++')
    workers=min(a.workers,len(os.sched_getaffinity(0)))
    manifest=dict(cameras=names,first=int(frames[0]),last=int(frames[-1]),count=len(frames),sizes=original.size,
                  requested_workers=a.workers,workers=workers,hold_fold=a.fold,held=int(held.sum()),
                  geometry=dict(minimum_calibrating_views=MIN_SUPPORT,initial_gate_px=INITIAL_GATE,final_gate_px=FINAL_GATE),
                  input=str(root),camera_source=str(a.camera_source),landmarks=str(a.landmarks))
    if a.crossfit_five:
        manifest.update(hold_fold=None,held=len(frames),crossfit_five=True)
        if len(np.unique(((frames-frames[0])//16)%5))!=5:
            raise ValueError('时段不足以覆盖全部五折')
    if a.check:
        print(json.dumps(manifest,ensure_ascii=False),flush=True)
        return
    out=a.output_root.absolute()
    if out.resolve(strict=True)!=out or not out.is_dir() or any(out.iterdir()) or out.is_relative_to(root):
        raise ValueError('输出必须是原图之外的全新空目录')
    save(out/'invocation.json',manifest)
    try:
        if a.crossfit_five:
            from crossfit import run_folds
            run_folds(a,root,names,frames,ticks,original,workers,out,solve_field,measure_all,step)
            result=dict(crossfit_five=True,frames=len(frames))
        else:
            with step(out,'独立场地标定'):
                initial,lens,anchors,moving=scene(root,names,frames,held,original,a.landmarks,out)
            with step(out,'准备原图提点'):
                library=radiance.compile_reader(out)
            with step(out,'单图提点和相邻帧测量'):
                data,links=radiance.scan(root,names,original.size,frames,ticks,held,out,workers,library)
            with step(out,'无名圆与场地联合标定'):
                T,P=solve_field(frames,held,out,workers,original.size,initial,lens,anchors,moving,data)
            with step(out,'逐帧独立交会和留机'):
                stereo,states=measure_all(out,workers,T,P,frames,held,data)
            with step(out,'确定连续身份和导出'):
                counts=np.array([np.bincount([r['camera'] for r in group],minlength=len(names)) for group in data])
                result=export(out,frames,names,ticks,held,T,P,data,stereo,states,links,counts)
    except Exception as e:
        save(out/'status.json',dict(complete=False,error=str(e),seconds=time.perf_counter()-t0))
        raise
    save(out/'status.json',dict(complete=True,seconds=time.perf_counter()-t0,finished=now()))
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
    run(args())
