"""统一原图左上角零基坐标。网格按帧、相机、物理点、像素分量排列。"""
from pathlib import Path
import csv,json,itertools
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
LAB=ROOT/'flightlab'
CAMS=[f'BC-PC{k}-C{i}' for k in ('01','08') for i in range(2)]
MARKS=['main_left','main_right','tail_left','tail_right']
FIRST=135
FRAMES=np.arange(FIRST,871)
def files(cam,frame):
    return ROOT/'input'/cam/f'frame_{frame:06d}.bmp'
def one(pattern):
    f,=ROOT.glob(pattern)
    return f
def legacy(ver='v5'):
    a=np.full((len(FRAMES),4,4,2),np.nan)
    pattern={'v5':'v5/results/*/artifacts/*明细.csv','v4':'v4/results/*/*坐标明细.csv'}[ver]
    with one(pattern).open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['识别状态']!='1':continue
            i=int(row['图片名'][6:12])-FIRST
            c=CAMS.index(row['相机'])
            if ver=='v5':
                k=MARKS.index(row['物理身份'])
                xy=float(row['原图x_top']),float(row['原图y_top'])
            else:
                k=1
                xy=float(row['x_像素']),2999-float(row['y_像素'])
            assert np.isnan(a[i,c,k]).all()
            a[i,c,k]=xy
    return a
def timing():
    # 硬件触发，设备时钟各有零点。由清单给出的十亿赫兹换算。
    ts=[]
    for c in CAMS:
        idx,stamp=np.loadtxt(ROOT/'input'/c/'frames.csv',delimiter=',',skiprows=1,usecols=(0,1),dtype=np.int64).T
        if not np.array_equal(idx,np.arange(len(idx))):raise ValueError(c)
        if not all(files(c,f).exists() for f in FRAMES):raise FileNotFoundError(c)
        ts.append(stamp-stamp[FIRST])
    ts=np.stack(ts,1)*1e-9
    if np.abs(np.diff(ts,axis=0)-0.04).max()>=.001 or np.ptp(ts,axis=1).max()>.0001:raise ValueError('同步检查未通过')
    return np.mean(ts[FRAMES],axis=1)
def read_prior():
    return json.loads((LAB/'work'/'a306.json').read_text())
def validation_frames():
    # 每五个 16 帧时间块保留一块，仅用于重投影及刚性检验。
    return ((FRAMES-FIRST)//16)%5==2
