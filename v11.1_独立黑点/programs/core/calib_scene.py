"""仅以独立 A306 标定包和当前训练时段的原始图像形成静态场景。"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,csv,json,time,sys,traceback
from contextlib import contextmanager
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'flightlab/work/black11/geometry'
from black_data import CAMERAS as CAMS
FRAMES=np.arange(135,871)
VAL=(FRAMES-135)//16%5==2
TZ=timezone(timedelta(hours=8))
cv2.setNumThreads(1)

def now():
    return datetime.now(TZ).isoformat(timespec='microseconds')

def update(path,values):
    with path.open('a',encoding='utf-8') as fp:
        fp.write(json.dumps(values,allow_nan=False,ensure_ascii=False)+'\n')

def save(path,data):
    with path.open('x',encoding='utf-8') as fp:json.dump(data,fp,ensure_ascii=False,indent=2,allow_nan=False)

def write_table(path,header,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(header.split(','))
        w.writerows(rows)

@contextmanager
def session(title,output=None):
    stamp=datetime.now(TZ).strftime('%Y%m%d_%H%M%S_%f')
    path=WORK/('v11.1_'+title)/'results'/('frame_000135-frame_000870_v11.1_'+title+'_'+stamp)
    if output is not None:
        path=Path(output).resolve()
        if not path.is_relative_to(ROOT/'flightlab'):raise ValueError('输出需要位于项目 flightlab 内')
    path.mkdir(parents=True,exist_ok=False)
    print(path,flush=True)
    t=time.perf_counter()
    log=path/'阶段日志.jsonl'
    update(log,dict(stage='start',started=now(),command=sys.argv,cameras=list(CAMS)))
    try:
        yield path
    except Exception:
        update(log,dict(stage='failed',finished=now(),seconds=time.perf_counter()-t,error=traceback.format_exc()))
        raise
    item=dict(stage='complete',finished=now(),seconds=time.perf_counter()-t)
    update(log,item)
    save(path/'pipeline_complete.json',item)

def external(camera_source):
    # 逐字段对照独立摄影棚标定包 parameters/cameras_raw4096.json，K 按该包 OpenCV 说明使用。
    path=Path(camera_source).resolve(strict=True)
    if not path.is_relative_to(ROOT) or path.name!='cameras_raw4096.json':
        raise ValueError('请指定独立 A306 原始标定包的 cameras_raw4096.json')
    ref=json.loads(path.read_text(encoding='utf-8-sig'))
    if len(CAMS)<2 or not set(CAMS).issubset(ref):raise ValueError('外部相机来源缺少选定机位，或数量小于二')
    T=np.zeros((len(CAMS),3,4));P=np.zeros((len(CAMS),9))
    for i,key in enumerate(CAMS):
        a=ref[key]
        if (a['width'],a['height'])!=(4096,3000):raise ValueError('外部标定分辨率异常')
        K=np.asarray(a['K'])
        T[i,:,:3]=a['R']
        T[i,:,3]=np.array(a['t'])*a['meters_per_unit']
        P[i,:4]=K[0,0],K[1,1],K[0,2],K[1,2]
        P[i,4:8]=a['distortion_opencv']
    np.testing.assert_allclose(T[:,:,:3].transpose(0,2,1)@T[:,:,:3],np.tile(np.eye(3),(len(CAMS),1,1)),atol=1e-10)
    return T,P

def centers(T):
    return -(T[:,:,:3].transpose(0,2,1)@T[:,:,3,None])[...,0]

def camera(p):
    return np.array([[p[0],0.,p[2]],[0.,p[1],p[3]],[0.,0.,1.]]),p[4:].copy()

def points(uv,p):
    # 以正向模型的解析导数求逆。对不可逆或未收敛的像素直接报错，禁止以未校正坐标代替。
    pixel=np.asarray(uv,dtype=float).reshape(-1,2)
    p=np.asarray(p,dtype=float)
    if p.shape!=(9,) or not np.isfinite(pixel).all() or not np.isfinite(p).all() or np.any(p[:2]<=0):
        raise ValueError('镜头参数或像素输入无效')
    if not len(pixel):return pixel.copy()
    target=(pixel-p[2:4])/p[:2]
    xy=target.copy()
    k1,k2,a,b,k3=p[4:]
    for _ in range(32):
        x,y=xy.T
        r=x*x+y*y
        q=1+r*(k1+r*(k2+k3*r))
        ex=x*q+2*a*x*y+b*(r+2*x*x)-target[:,0]
        ey=y*q+2*b*x*y+a*(r+2*y*y)-target[:,1]
        m=2*(k1+r*(2*k2+3*k3*r))
        u=q+m*x*x+2*a*y+6*b*x
        v=m*x*y+2*a*x+2*b*y
        w=q+m*y*y+6*a*y+2*b*x
        det=u*w-v*v
        if not np.all((u>0)&(det>2*np.finfo(float).eps*(u*u+2*v*v+w*w))):
            raise ArithmeticError('镜头局部映射不可逆')
        if max(np.abs(ex).max()*p[0],np.abs(ey).max()*p[1])<1.e-9:return xy
        xy-=np.column_stack((w*ex-v*ey,u*ey-v*ex))/det[:,None]
    raise ArithmeticError('镜头反畸变未收敛')

def frame(camera_name,f,input_root):
    if camera_name not in CAMS or f not in FRAMES[~VAL]:raise ValueError('不得使用非标定时段或未知相机')
    path=input_root/camera_name/f'frame_{int(f):06d}.bmp'
    im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if im is None or im.shape!=(3000,4096) or im.dtype!=np.uint8:raise ValueError(str(path))
    return im

def store_image(path,im):
    if path.exists() or not cv2.imwrite(str(path),im):raise IOError(path)

def plate(out,n=23,input_root=ROOT/'input'):
    input_root=Path(input_root).resolve(strict=True)
    if not input_root.is_relative_to(ROOT):raise ValueError('输入需要位于项目目录内')
    # A、B 两组曝光用于独立重复性检查，逐像素时间中位数不需要飞机、目标模板或任何旧坐标。
    if n%2!=1 or n*2>np.count_nonzero(~VAL):raise ValueError('每组需奇数帧且两组不交叠')
    dev=FRAMES[~VAL]
    step=np.linspace(0,len(dev)-1,n*2).round().astype(int)
    exposure=dev[step]
    if len(np.unique(exposure))!=2*n:raise ValueError('存在重复图像')
    save(out/'configuration.json',dict(cameras=list(CAMS),input_root=str(input_root),calibration_indices=dev.tolist(),holdout_indices=FRAMES[VAL].tolist(),
        subset_A=exposure[::2].tolist(),subset_B=exposure[1::2].tolist(),method='各机同像素时间中位数，不使用任何区域或历史检测结果'))
    timing=[]
    overview=[]
    for cam in CAMS:
        for side,seq in enumerate((exposure[::2],exposure[1::2])):
            started=now()
            t0=time.perf_counter()
            raw=np.empty((n,3000,4096),'u1')
            for k,f in enumerate(seq):
                t=time.perf_counter()
                raw[k]=frame(cam,f,input_root)
                timing.append([cam,int(f),'AB'[side],now(),time.perf_counter()-t])
            # 每 100 行独立排序，避免再分配一套全分辨率影像。
            outim=np.empty_like(raw[0])
            for y in range(0,outim.shape[0],100):
                arr=np.moveaxis(raw[:,y:y+100],0,-1).copy()
                arr.partition(n//2,axis=-1)
                outim[y:y+100]=arr[:,:,n//2]
            del raw
            store_image(out/(cam+'_'+'AB'[side]+'.png'),outim)
            if side==0:overview.append(cv2.resize(outim,(1024,750),interpolation=cv2.INTER_AREA))
            update(out/'阶段日志.jsonl',dict(camera=cam,side=side,started=started,finished=now(),seconds=time.perf_counter()-t0,images=len(timing)))
            print(cam,'AB'[side],len(timing),flush=True)
    columns=int(np.ceil(np.sqrt(len(CAMS))))
    rows=(len(CAMS)+columns-1)//columns
    preview=np.zeros((rows*750,columns*1024),dtype=np.uint8)
    for j,image in enumerate(overview):
        r,c=divmod(j,columns)
        preview[r*750:(r+1)*750,c*1024:(c+1)*1024]=image
    store_image(out/'preview.jpg',preview)
    write_table(out/'逐帧读图.csv','相机,帧号,分组,完成_北京时间,秒',timing)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-set',type=int,default=23)
    parser.add_argument('--input',type=Path,default=ROOT/'input')
    parser.add_argument('--output',type=Path)
    options=parser.parse_args()
    with session('静态场景',options.output) as out:plate(out,options.per_set,options.input)
