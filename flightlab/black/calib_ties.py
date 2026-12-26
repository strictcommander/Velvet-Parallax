"""基于已建立对应的黑点或固定地标独立标定，保留全部残差，不访问历史飞行测量。"""
import argparse
import time
from pathlib import Path
import pycolmap as pc
import numpy as np
from calib_scene import ROOT,WORK,CAMS,FRAMES,VAL,session,save,now,update,write_table,centers
from calib_optics import Bundle,triangulate,project,camera_frame
from calib_match import stats

TERMS={'pose':(), 'k1':(4,), 'radial':(4,5), 'tangential':(4,5,6,7)}

def check_file(p):
    q=Path(p).resolve(strict=True)
    if not q.is_relative_to(ROOT/'flightlab') or not q.is_file():raise ValueError('只接受本轮来源明确的标定文件')
    return q

def measurements(filename):
    with np.load(check_file(filename),allow_pickle=False) as data:
        f=data['frames']
        if 'cameras' in data:
            # 原始逐帧跟踪保存从零开始的机位编号，独立测量文件也可以直接保存机位名。
            keys=data['cameras']
            expected=np.arange(len(CAMS)) if keys.dtype.kind in 'iu' else np.asarray(CAMS)
            if not np.array_equal(keys,expected):raise ValueError('黑点观测机位顺序不符')
        if f.ndim!=1 or np.any(np.diff(f)<=0) or not np.isin(f,FRAMES[~VAL]).all():
            raise ValueError('仅允许开发时段，禁止读取外层留出数据')
        x=np.asarray(data['obs'],float)
    if not len(f):raise ValueError('没有开发段观测')
    if x.ndim!=4 or x.shape[0]!=len(f) or x.shape[1]!=len(CAMS) or x.shape[-1]!=2:raise ValueError('应为帧、机位、身份、xy')
    if np.any(np.isfinite(x[...,0])!=np.isfinite(x[...,1])) or np.isinf(x).any():raise ValueError('半缺失或无穷坐标')
    seen=np.isfinite(x[...,0])
    uv=x[seen]
    if np.any(uv<0) or np.any(uv>=[4096,3000]):raise ValueError('原始图像坐标越界')
    for row,mask in zip(x.reshape(-1,x.shape[2],2),seen.reshape(-1,x.shape[2])):
        if len(np.unique(row[mask],axis=0))!=mask.sum():raise ValueError('一个机位的同一测量被重复使用')
    return f,x.transpose(0,2,1,3)

def report(x,T,P):
    xyz,e=triangulate(x,T,P)
    known=np.isfinite(x[...,0])
    n=known.sum(-1,keepdims=True)
    eligible=known&(n>=3)
    held=np.full_like(x,np.nan)
    for c in range(len(T)):
        y=x.copy()
        y[...,c,:]=np.nan
        z=triangulate(y,T,P)[0]
        projection,depth=project(z,T,P)
        if np.any(depth[...,c][eligible[...,c]]<=0):raise ArithmeticError('保留机位深度非正')
        held[...,c,:]=projection[...,c,:]-x[...,c,:]
    d=np.linalg.norm(held,axis=-1)
    np.testing.assert_array_equal(np.isfinite(d),eligible)
    return xyz,e,d

def summary(e,d):
    re=e[np.isfinite(e)];he=d[np.isfinite(d)]
    return dict(reprojection=stats(re),held_fixed_match=stats(he),reprojection_above_1=int((re>1).sum()),held_above_1=int((he>1).sum()))

def assemble(out,T,P,xyz,x,frames):
    # 同一时刻同一物理点形成一条多机轨迹；不要求运动中的物体跨时刻静止。
    sparse=out/'sparse'/'0'
    sparse.mkdir(parents=True)
    recon=pc.Reconstruction()
    if len(CAMS)!=len(T):raise ValueError('机位名列表与外参数量不符')
    seen=np.isfinite(x[...,0])
    index=np.cumsum(seen.reshape(-1,len(T)),axis=0).reshape(seen.shape)-1
    for c,p in enumerate(P):
        if p[8]!=0.:raise ValueError('当前导出 OPENCV 只支持两阶径向畸变')
        params=p[:8].copy()
        # COLMAP 的首像素中心为 (0.5,0.5)，主点与实测点同时换算。
        params[2:4]+=.5
        cam=pc.Camera(model='OPENCV',width=4096,height=3000,camera_id=c+1,params=params)
        recon.add_camera_with_trivial_rig(cam)
        xy=x[...,c,:][seen[...,c]]+.5
        if not len(xy):raise ValueError(('本机无实测点',CAMS[c]))
        im=pc.Image(name=CAMS[c]+'.bmp',keypoints=xy,camera_id=c+1,image_id=c+1)
        recon.add_image_with_trivial_frame(im,pc.Rigid3d(T[c]))
    ids=[]
    for i,k in np.argwhere(np.isfinite(xyz[...,0])):
        track=pc.Track()
        for c in np.flatnonzero(seen[i,k]):track.add_element(int(c+1),int(index[i,k,c]))
        idx=recon.add_point3D(xyz[i,k],track)
        ids.append([idx,int(frames[i]),int(k),int(seen[i,k].sum())])
    recon.update_point_3d_errors()
    recon.write(sparse)
    check=pc.Reconstruction(sparse)
    if check.num_reg_images()!=len(T) or check.num_points3D()!=len(ids):raise ArithmeticError('导出后重建数量不一致')
    for c in range(len(T)):
        im=check.images[c+1]
        np.testing.assert_allclose(im.cam_from_world().matrix(),T[c],rtol=0,atol=1.e-10)
        np.testing.assert_allclose(np.array([k.xy for k in im.points2D])-.5,x[...,c,:][seen[...,c]],rtol=0.,atol=1.e-10)
    write_table(out/'COLMAP三维点索引.csv','COLMAP编号,帧号,身份列号,相机数',ids)
    return dict(pycolmap=pc.__version__,points=check.num_points3D(),images=check.num_reg_images(),
                mean_point_error=float(check.compute_mean_reprojection_error()))

def solve(x,T,P,method,markers,fixed_centers):
    if method=='reference':return T,P,[],None
    joined=np.concatenate([markers,x.reshape(-1,len(T),2)])
    b=Bundle(T,P,joined,TERMS[method],fixed_centers=fixed_centers)
    diff=b.verify()
    trace=[]
    t,p,_=b.fit(trace)
    return t,p,trace,diff

def run(out,initial,observation,method,folds,fixed_centers):
    from calib_anchor import world
    with np.load(check_file(initial),allow_pickle=False) as data:
        T,P=data['T'],data['P']
        if data['cameras'].tolist()!=list(CAMS):raise ValueError('场地机位顺序不符')
        names=data['anchors'].tolist()
        markers=data['obs_A'];repeat=data['obs_B']
        if markers.shape!=(len(names),len(CAMS),2) or markers.shape!=repeat.shape:raise ValueError('场地固定点形状不符')
    if not np.array_equal(np.isfinite(markers),np.isfinite(repeat)):raise ValueError('场地固定点复测可见性不符')
    if np.any(np.isfinite(markers[...,0]).sum(axis=1)<2):raise ValueError('缺少双机固定点')
    camera_frame(T,P)
    frames,x=measurements(observation)
    blocks,indices=np.unique((frames-135)//16,return_inverse=True)
    if len(blocks)<folds or folds<2:raise ValueError('每折需有不重叠的开发段时间块')
    group=indices%folds
    save(out/'configuration.json',dict(initial=str(check_file(initial).relative_to(ROOT)),observations=str(check_file(observation).relative_to(ROOT)),
        method=method,folds=folds,fixed_centers=fixed_centers,frames=frames.tolist(),rule='按出现的连续16帧单元顺序取余划折。外层留时段未参与。场景固定点及每个黑点等权，固定对应的几何自检。'))
    results={}
    errs={};view={}
    for mode in ('reference',method):
        errs[mode]=np.full(x.shape[:-1],np.nan)
        view[mode]=np.full(x.shape[:-1],np.nan)
        for j in range(folds):
            use=group==j
            if not use.any():raise ValueError('当前分组缺少观测')
            started=now()
            a,b,trace,grad=solve(x[~use],T,P,mode,markers,fixed_centers)
            _,e,d=report(x[use],a,b)
            errs[mode][use]=e;view[mode][use]=d
            update(out/'阶段日志.jsonl',dict(stage='cross',started=started,finished=now(),mode=mode,fold=j,gradient=grad,
                                         iterations=len(trace),summary=summary(e,d)))
        results[mode]=summary(errs[mode],view[mode])
    np.testing.assert_array_equal(np.isfinite(errs['reference']),np.isfinite(errs[method]))
    np.testing.assert_array_equal(np.isfinite(view['reference']),np.isfinite(view[method]))
    t,p,trace,grad=solve(x,T,P,method,markers,fixed_centers)
    xyz,e,d=report(x,t,p)
    results.update(fit=summary(e,d),gradient_error=grad,centers=centers(t).tolist(),
                   full_observations=int(np.isfinite(x[...,0]).sum()),eligible_points=int(np.isfinite(xyz[...,0]).sum()))
    X,train=triangulate(markers,t,p)
    tb,A=world(X,names,t)
    camera_frame(tb,p)
    repeated=np.linalg.norm(project(X,t,p)[0]-repeat,axis=-1)
    results['static_fit']=stats(train[np.isfinite(train)])
    results['static_repeat']=stats(repeated[np.isfinite(repeated)])
    results['center_displacement_mm']=(1000.*np.linalg.norm(centers(t)-centers(T),axis=-1)).tolist()
    results['lens_change']=(p-P).tolist()
    results['colmap']=assemble(out,t,p,xyz,x,frames)
    np.savez(out/'cameras.npz',T=t,P=p,cameras=np.array(CAMS),coordinate_system='external_survey',frames=frames,T_base=tb,external_from_base=A,
        anchors=np.array(names),xyz=X,obs_A=markers,obs_B=repeat)
    write_table(out/'优化过程.csv','迭代,试探,阻尼,改前平方和,改后平方和,接受',trace)
    def cell(x):return x if np.isfinite(x) else ''
    rows=[]
    for i,f in enumerate(frames):
        started=now();t0=time.perf_counter()
        for k,c in np.argwhere(np.isfinite(x[i,...,0])):
            q=(i,k,c)
            rows.append([int(f),CAMS[c],k,*x[q],group[i],cell(errs['reference'][q]),cell(errs[method][q]),
                         cell(view['reference'][q]),cell(view[method][q]),cell(e[q]),cell(d[q])])
        update(out/'逐帧导出.jsonl',dict(frame=int(f),started=started,finished=now(),seconds=time.perf_counter()-t0))
    write_table(out/'开发段逐项标定.csv','帧号,相机,身份列号,x,y,折号,初始重投影_px,留段重投影_px,初始固定对应留机_px,留段固定对应留机_px,拟合重投影_px,拟合固定对应留机_px',rows)
    save(out/'几何复核.json',results)
    print(results,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('initial',type=Path);cli.add_argument('observations',type=Path)
    cli.add_argument('--method',choices=tuple(TERMS),default='radial')
    cli.add_argument('--folds',type=int,default=5)
    cli.add_argument('--fixed-centers',action='store_true')
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    if args.folds<2:raise ValueError('至少需要两折')
    with session('黑点标定_'+args.method,args.output) as out:run(out,args.initial,args.observations,args.method,args.folds,args.fixed_centers)
