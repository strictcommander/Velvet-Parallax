"""按整组分配读图后的 CPU 运算，在独立进程内完成原图测量和身份联合求解。"""
import sys,json
from pathlib import Path
from time import perf_counter
import numpy as np
import cv2
from tracks import CAMS,files
from recording import now
from landmark_measure import measure
from fast_assign import assign
def one_cam(cam,frame,xy,packed=False):
    # 父进程已验证 BMP 规格，此处只把局部测量所需区域映射到内存中。
    gray=np.memmap(files(cam,frame),dtype=np.uint8,mode='r',offset=1078,shape=(3000,4096))[::-1]
    return measure((gray,np.asarray(xy,dtype=float).reshape(-1,3)),packed=packed)
def compute(job,X,T,P,gate,solver=None):
    stamp=perf_counter()
    frame,co=job
    if isinstance(co,dict):
        # 同一时间的四机任务可以同时执行，物理身份分配要等四路全部返回。
        if co['kind']=='measure':
            values=one_cam(CAMS[co['i']],frame,co['peaks'],packed=solver is not None)
            return [frame,co['i'],values,stamp,perf_counter()]
        if co['kind']!='assign':raise ValueError('未知测量阶段')
        fine=co['points']
    else:
        fine=[one_cam(cam,frame,xy,packed=solver is not None) for cam,xy in zip(CAMS,co,strict=True)]
    if len(fine)!=len(CAMS):raise ValueError('四路帧未收齐')
    views=[np.array(q,dtype=float).reshape(-1,8) for q in fine]
    t=perf_counter()
    args=(X,T,P,gate) if solver is None else (X,T,P,gate,solver)
    sol=assign(views,*args) if sum(map(len,views))>=4 else None
    answer=None
    if sol is not None:
        ids,A,err,S=sol
        answer=[ids,A.tolist(),S.tolist()]
    return [int(frame),fine,answer,stamp,t,perf_counter(),now()]
def main(calibration,gate,mode='classic'):
    if mode=='exact':from differential import analytic_pose as solver
    elif mode=='classic':solver=None
    else:raise ValueError('未知测量模式')
    cv2.setNumThreads(1)
    with np.load(calibration) as f:X,T,P=[f[k] for k in ['body','T','P']]
    print('ready',flush=True)
    for row in sys.stdin:
        print(json.dumps(compute(json.loads(row),X,T,P,gate,solver),allow_nan=False,separators=(',',':')),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),float(sys.argv[2]),*sys.argv[3:])
