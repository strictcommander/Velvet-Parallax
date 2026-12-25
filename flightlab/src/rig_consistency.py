"""在冻结的识别和相机参数下检验多机几何。只做误差诊断，不修改观测或位姿。"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation
import recording
from recording import Session,now,save,table
from tracks import CAMS,FRAMES,LAB,MARKS,ROOT,validation_frames
from body import optimize,rigid,centers,project,triangulate
from rig_refine import pose_init
from rig_evidence import stats

def inputs(path):
    path=path.resolve(strict=True)
    if not path.is_relative_to(LAB):raise ValueError('只读取本项目结果')
    if not json.loads((path/'pipeline_complete.json').read_text())['completed']:
        raise ValueError('该次测量未完成')
    return path

def shapes(src,x):
    # 原始测量记录以逐像素精确匹配找回椭圆，无最近邻配对。
    result=np.full((*x.shape[:-1],5),np.nan)
    with (src/'measurements.jsonl').open() as fp:
        for i,line in enumerate(fp):
            rec=json.loads(line)
            if FRAMES[i]!=rec['frame'] or len(rec['points'])!=len(CAMS):
                raise ValueError('帧或机位顺序异常')
            for c,hits in enumerate(rec['points']):
                index={}
                for item in hits:
                    key=tuple(item[1:3])
                    if key in index and index[key]!=item[3:]:raise ValueError('同坐标有多个轮廓')
                    index[key]=item[3:]
                for k in np.flatnonzero(np.isfinite(x[i,:,c,0])):
                    result[i,k,c]=index[tuple(x[i,k,c])]
    if i+1!=len(FRAMES):raise ValueError('帧数异常')
    np.testing.assert_array_equal(np.isfinite(result).all(-1),np.isfinite(x).all(-1))
    return result

def geometry(x,B,A,T,P,M):
    seen=np.isfinite(x[...,0])
    n=seen.sum(-1,keepdims=True)
    xyz,e=triangulate(x,T,P)
    np.testing.assert_array_equal(np.isfinite(e),seen&(n>=2))
    predicted=np.full_like(x,np.nan)
    for c in range(4):
        others=x.copy()
        others[:,:,c]=np.nan
        pts=triangulate(others,T,P)[0]
        q,z=project(pts,T,P)
        required=(seen&(n>=3))[:,:,c]
        if not np.all(z[:,:,c][required]>0):raise ValueError('留机投影不在相机前方')
        predicted[:,:,c][required]=q[:,:,c][required]
    delta=x-predicted
    full=seen&(n>=3)
    np.testing.assert_array_equal(np.isfinite(delta).all(-1),full)
    # OpenCV 椭圆角度对应第一轴。按实际长短轴排序，方向取绝对值。
    angle=np.radians(M[...,2])+np.where(M[...,0]>M[...,1],np.pi/2,0)
    short=np.stack((np.cos(angle),np.sin(angle)),axis=-1)
    long=np.stack((-short[...,1],short[...,0]),axis=-1)
    ds=np.abs((delta*short).sum(-1))
    dl=np.abs((delta*long).sum(-1))
    np.testing.assert_allclose((ds**2+dl**2)[full],(delta**2).sum(-1)[full],atol=1.e-12)
    point=np.array([rigid(B,pose) for pose in A])
    ray=centers(T)[None,None]-point[:,:,None]
    # 机身参考平面只是视角代理，机翼存在上反角或弯曲时与贴纸实际平面不同。
    normal=A[:,None,None,:,2]
    elevation=np.rad2deg(np.arctan2(np.abs((ray*normal).sum(-1)),np.linalg.norm(np.cross(ray,normal),axis=-1)))
    return xyz,e,predicted,dl,ds,elevation

def influence(x,B,A,T,P,k,c,xyz):
    # 单项留出用于复算灵敏度。只依赖其余点生成初值、求解和投影。
    y=x.copy()
    y[k,c]=np.nan
    z=triangulate(y,T,P)[0]
    obs=y.transpose(1,0,2)
    seed=pose_init(B,obs,z,T,P)
    solution=optimize(B,obs,T,P,seed)
    if solution is None:raise ArithmeticError('留出位姿不可解')
    alt=solution[0]
    return [1000*np.linalg.norm(z[k]-xyz[k]),1000*np.linalg.norm(alt[:,3]-A[:,3]),
            np.rad2deg(Rotation.from_matrix(alt[:,:3]@A[:,:3].T).magnitude())]

def audit(log,source,merged):
    with log.stage('读取冻结观测与轮廓'):
        a=np.load(merged/'association.npz')
        original=np.load(source/'association.npz')
        for name in ('T','P','obs','body'):np.testing.assert_array_equal(a[name],original[name])
        x=a['obs'].transpose(0,2,1,3)
        B,A,T,P=[a[key] for key in ('body','poses','T','P')]
        if np.isinf(x).any() or np.any(np.isnan(x[...,0])!=np.isnan(x[...,1])):raise ValueError('坐标异常')
        if not np.isfinite(A).all():raise ValueError('缺少机体姿态')
        M=shapes(source,x)
        v=validation_frames()
        save(log.out/'configuration.json',dict(measured=str(source.relative_to(ROOT)),merged=str(merged.relative_to(ROOT)),
            definition='同一帧同一身份至少两机重投影，至少三机时用其余机位预测所留机位。平面角度取机体坐标的 XY 参考面。'))
    with log.stage('多机重投影与逐机留出'):
        xyz,e,pred,dl,ds,ang=geometry(x,B,A,T,P,M)
        np.testing.assert_allclose(np.load(merged/'artifacts/world.npz')['xyz'],xyz,atol=1.e-8)
        loo=np.linalg.norm(x-pred,axis=-1)
        rows=[];sensitive=[];timer=[]
        large=e>1
        for i,f in enumerate(FRAMES):
            start=now()
            t0=perf_counter()
            for k,c in np.argwhere(np.isfinite(x[i,:,:,0])):
                u=(i,k,c)
                entry=[f,CAMS[c],MARKS[k],int(v[i]),*x[u],int(np.isfinite(x[i,k,:,0]).sum()),ang[u],
                       min(M[u][:2]),max(M[u][:2]),*M[u][2:],e[u],*pred[u],loo[u],dl[u],ds[u]]
                rows.append(['' if isinstance(z,(float,np.floating)) and not np.isfinite(z) else z for z in entry])
                if large[u]:
                    if not np.isfinite(loo[u]) or a['outline'][i]:raise ValueError('超过门限的观测不具备完整白点复核条件')
                    change=influence(x[i],B,A[i],T,P,k,c,xyz[i])
                    if not np.isfinite(change).all():raise ArithmeticError('三维或姿态变化无解')
                    sensitive.append([*entry,*change])
            timer.append([f,start,now(),perf_counter()-t0])
            if (i+1)%32==0 or i+1==len(FRAMES):log.update(completed_images=4*(i+1))
        columns='帧号,相机,物理身份,标定留出,原图x,原图y,机位数,视线与机身平面夹角_deg,短轴全长_px,长轴全长_px,第一轴方向_deg,轮廓拟合均方根_px,亮暗差,重投影差_px,留机预测x,留机预测y,留机差_px,沿长轴绝对差_px,沿短轴绝对差_px'.split(',')
        table(log.art/'全量多机复核.csv',columns,rows)
        table(log.art/'超一像素影响.csv',columns+['单项留出三维点变化_mm','单项留出机身位置变化_mm','单项留出机身转角变化_deg'],sensitive)
        table(log.art/'逐帧核验时间.csv',['帧号','开始_北京时间','完成_北京时间','逐项核验秒'],timer)
    with log.stage('全量核验'):
        def summary(selector):
            re=selector&np.isfinite(e)
            held=selector&np.isfinite(loo)
            return dict(observations=int(np.count_nonzero(selector&np.isfinite(x[...,0]))),
                        reproject=stats(e[re]),held_camera=stats(loo[held]),long_axis=stats(dl[held]),short_axis=stats(ds[held]),
                        over_one=int(np.count_nonzero(re&large)),long_dominates=int(np.count_nonzero(held&(dl>ds))),
                        angle_below_20=int(np.count_nonzero(re&(ang<20))))
        result=dict(all=summary(True),calibration_blocks=summary(~v[:,None,None]),holdout=summary(v[:,None,None]),
                    over_one=summary(large),affected_frames=np.unique(FRAMES[np.any(large,(1,2))]).tolist(),
                    position_note='比较单项留出复算与原解。整套正式观测与位姿未改变。')
        for j,key in enumerate(['point_mm','center_mm','rotation_deg']):
            result[key]=stats(np.array([r[-3+j] for r in sensitive]))
        if len(rows)!=result['all']['observations'] or len(sensitive)!=result['all']['over_one']:
            raise ValueError('统计口径不一致')
        save(log.art/'几何误差复核.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='识别结果目录，包含 measurements.jsonl')
    parser.add_argument('merged',type=Path,help='合并轮廓后的位姿目录')
    args=parser.parse_args()
    recording.LAB=LAB/'work'/'geometry_r2'
    with Session('rig_consistency','多机几何误差复核',4*len(FRAMES)) as log:
        audit(log,inputs(args.source),inputs(args.merged))
