"""v11.1 的投影与最近邻代价。栅格仅为快速索引，仍使用原始亚像素测量。"""
from pathlib import Path
import ctypes as ct
from datetime import datetime
import subprocess
import numpy as np
from black_data import WORK, ZONE, report, checked

HERE = Path(__file__).resolve().parent
_ENTRY = None


def build(folder):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(WORK.resolve()):
        raise ValueError('原生库只能在本次工作区构建')
    folder.mkdir(exist_ok=False)
    cmd = ['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','-Wall','-Wextra','-Werror',
           str(HERE/'black_rank.cpp'),'-o',str(folder/'rank.so')]
    begin = datetime.now(ZONE)
    proc = subprocess.run(cmd,capture_output=True,text=True)
    report(folder/'构建.json',dict(start=begin.isoformat(),end=datetime.now(ZONE).isoformat(),
           args=cmd,status=proc.returncode,diagnostic=proc.stderr))
    proc.check_returncode()


def bind(folder):
    global _ENTRY
    f = ct.CDLL(str(checked(Path(folder)/'rank.so'))).score_views
    d = np.ctypeslib.ndpointer(np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
    i = np.ctypeslib.ndpointer(np.int32,flags=('C_CONTIGUOUS','ALIGNED'))
    f.argtypes = [ct.c_int]*5+[d,d,d,d,i,i,d,ct.c_double,ct.c_double,d]
    f.restype = ct.c_int
    _ENTRY = f


def evaluate(views, body, poses, radius):
    if _ENTRY is None:
        raise RuntimeError('尚未绑定本次独立构建的投影库')
    H,B,T,P,xy = [np.require(x,dtype=float,requirements=['C','A'])
                  for x in (poses,body,views.T,views.P,views.xy)]
    used, cam = [np.require(x,dtype=np.int32,requirements=['C','A']) for x in (views.cameras,views.cam)]
    n,m,c,u,v = len(H),len(B),len(T),len(used),len(cam)
    if (H.shape!=(n,3,4) or B.shape!=(m,3) or T.shape!=(c,3,4) or P.shape!=(c,9)
        or xy.shape!=(v,2) or used.shape!=(u,) or cam.shape!=(v,) or views.scale is None
        or not np.isfinite([radius,views.scale]).all() or len(np.unique(used))!=u
        or max(n*12,m*3,c*12,v*9)>=np.iinfo(np.int32).max):
        raise ValueError('投影库参数格式错误')
    scores = np.empty(n)
    rc = _ENTRY(n,m,c,u,v,H,B,T,P,used,cam,xy,radius,views.scale,scores)
    if rc:
        raise ValueError(f'投影库输入或内存错误 {rc}')
    return scores
