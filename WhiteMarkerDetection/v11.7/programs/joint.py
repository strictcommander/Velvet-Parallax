"""同步地标及开发时段四标记联合求相机、可变形四点模型，直接测量按相机独立交会。"""
import json
import numpy as np
from dataclasses import replace
from itertools import combinations
from field_calibration import extrinsics,centers,triangulate,world,stats,project,initialise,orient
from camera_geometry import Optic,verify_lens
from elastic import Elastic
from reconstruction import save,table,now
from tracks import FRAMES


def score(errors):
    values=errors[np.isfinite(errors)]
    out=stats(values)
    if len(values):
        out['mean']=float(values.mean())
    return out


def solve_camera(T,P,landmarks,dynamic,frames,keys,turned):
    # 先仅按独立交会求相机，再以开发点实测噪声和长宽离散度估计空间形变的量级。
    free=Optic(T,P,np.concatenate((landmarks,dynamic)),turned)
    d0=free.verify()
    base_trace=[]
    (r,c,p,_),g0,c0=free.solve(base_trace)
    T0=extrinsics(np.asarray(r,float),np.asarray(c,float))
    P0=np.asarray(p,float)
    verify_lens(P0)
    model=Elastic(T0,P0,landmarks,dynamic,frames,keys,turned)
    derivative=model.verify()
    trace=[]
    state,gradient,condition=model.solve(trace)
    R,C,Q,x,rot,pos,z=(np.asarray(row,float)for row in state)
    verify_lens(Q)
    body=model.M@z
    shape_xyz=x[len(landmarks):][np.argsort(model.order)]
    details=dict(gradient=gradient,condition=condition,derivative_error=derivative,iterations=len(trace),
                 free_solve=dict(gradient=g0,condition=c0,derivative_error=d0,iterations=len(base_trace)),
                 deformation_scale=model.meta,template_frames=model.nb)
    extra=dict(free_T=T0,free_P=P0,body=body,elastic_training_xyz=shape_xyz,elastic_mask=model.grouped,
               template_frames=model.f,template_poses=np.concatenate((rot,pos[...,None]),axis=2))
    return extrinsics(R,C),Q,trace,details,extra,base_trace


def test_landmarks(T0,P,train,repeat,turned,dynamic,frames,keys):
    # 一折只看到其余三组场地地标，复测像点待本折标定完成才用于核验。
    turnmask=np.isin(np.arange(len(T0)),turned)
    initial=orient(initialise(T0,P,train,turnmask),P,train)
    t,p,_,_,_,_=solve_camera(initial,P,train,dynamic,frames,keys,turned)
    _,errors=triangulate(repeat,t,p)
    loo=np.full_like(errors,np.nan)
    for c in range(len(t)):
        good=np.isfinite(repeat[:,c,0]) & (np.isfinite(repeat[:,:,0]).sum(1)>=3)
        if not good.any():
            continue
        xy=repeat[good].copy()
        xy[:,c]=np.nan
        xyz,_=triangulate(xy,t,p)
        uv,_=project(xyz,t,p)
        loo[good,c]=np.linalg.norm(uv[:,c]-repeat[good,c],axis=-1)
    return errors,loo


def submit_sites(pool,T0,P,landmarks,repeat,names,turned,dynamic,frames,keys):
    labels=np.array([[k for k,z in enumerate(names) if z[0]==tag[0]].index(j)%4 for j,tag in enumerate(names)])
    jobs=[]
    for j in range(4):
        held=labels==j
        job=pool.submit(test_landmarks,T0,P,landmarks[~held],repeat[held],turned,dynamic,frames,keys)
        jobs.append((held,job))
    return labels,jobs


def site_check(out,repeat,names,labels,jobs):
    errors=np.full(repeat.shape[:2],np.nan)
    loo=np.full_like(errors,np.nan)
    for held,job in jobs:
        errors[held],loo[held]=job.result()
    if not np.array_equal(np.isfinite(errors),np.isfinite(repeat[...,0])):
        raise ArithmeticError('场地交叉检验数量不一致')
    with (out/'field_cross.npz').open('xb') as fp:
        np.savez(fp,labels=labels,reprojection=errors,hold_camera=loo,names=np.array(names))
    return dict(landmark=score(errors),camera=score(loo),
                note='整点四折移出场地地标，用第二组原图复核。动态身份由完整现场初标形成，故属于固定动态对应关系下的条件检验。')


def joint_calibration(out,calib,development,held,pool):
    start=now()
    mask=~held
    if np.any(np.isfinite(development[~mask])):
        raise ValueError('开发点含留出帧')
    f,m=np.nonzero(np.isfinite(development[...,0]).sum(1)>=2)
    dynamic=development[f,:,m,:]
    with np.load(out/'field'/'cameras.npz') as site:
        landmarks,repeat,names=site['obs_A'],site['obs_B'],site['anchors'].tolist()
        T0=site['T_initial']
    settings=json.loads((out/'field'/'configuration.json').read_text())['landmarks']
    turned=tuple(i for i,c in enumerate(calib.cameras) if c in settings['reoriented'])
    fixed=tuple(i for i in range(len(calib.cameras)) if i not in turned)
    observations=np.concatenate([landmarks,dynamic])
    nsite=len(landmarks)
    _,lens=calib.compact()
    # 主标定和各折检验没有先后依赖。只使用现有进程池，避免增加额外并发。
    main=pool.submit(solve_camera,calib.T,lens,landmarks,dynamic,FRAMES[f],m,turned)
    tests=submit_sites(pool,T0,lens,landmarks,repeat,names,turned,dynamic,FRAMES[f],m)
    T,P,trace,quality,extra,base_trace=main.result()
    K=calib.K.copy()
    K[:,0,0],K[:,1,1],K[:,:2,2]=P[:,0],P[:,1],P[:,2:4]
    corrected=replace(calib,T=T,K=K,d=P[:,4:].copy())
    _,e0=triangulate(observations,calib.T,lens)
    X1,e1=triangulate(observations,T,P)
    if not np.array_equal(np.isfinite(e0),np.isfinite(e1)):
        raise ArithmeticError('校准前后交会数量不一致')
    survey=centers(calib.T)
    fitted=centers(T)
    np.testing.assert_allclose(fitted[list(fixed)],survey[list(fixed)],rtol=0.,atol=1.e-9)
    tb,transform=world(X1[:nsite],names,T)
    xyz_base=(X1[:nsite]-transform[:3,3])@transform[:3,:3]
    u=project(X1[:nsite],T,P)[0]
    np.testing.assert_allclose(project(xyz_base,tb,P)[0],u,rtol=0.,atol=1.e-8)
    baselines=[dict(pair=[a,b],length_m=float(np.linalg.norm(survey[a]-survey[b])))for a,b in combinations(fixed,2)]
    cross=site_check(out,repeat,names,*tests)
    free_xyz,free_errors=triangulate(dynamic,extra['free_T'],extra['free_P'])
    details=dict(started=start,finished=now(),static_landmarks=nsite,develop_points=len(f),develop_frames=len(np.unique(f)),
                 model='未转向相机光心固定，转向机光心可调。各机估计转角、等焦距、主点、双径向与双切向系数，空间标记允许偏离共同模板',
                 train_obs=int(np.isfinite(dynamic[...,0]).sum()),held_in_fit=0,scale_px=1.,
                 static_before=score(e0[:nsite]),static_after=score(e1[:nsite]),
                 repeated_scene_after=score(np.linalg.norm(u-repeat,axis=-1)),conditional_field_cv=cross,
                 dynamic_before=score(e0[nsite:]),dynamic_free=score(free_errors),dynamic_after=score(e1[nsite:]),
                 fixed_baselines=baselines,free_centers=[calib.cameras[j]for j in turned],
                 survey_center_shift_mm=(1000*np.linalg.norm(fitted-survey,axis=1)).tolist(),
                 focal_shift_px=(P[:,0]-lens[:,0]).tolist(),principal_shift_px=(P[:,2:4]-lens[:,2:4]).tolist(),
                 coordinate_system='未转向相机光心沿用勘测系米制坐标。其余光心差是估计量，非外部实测位移。另存四孔基座系变换。',**quality)
    save(out/'joint.json',details)
    table(out/'联合标定迭代.csv',['迭代','试探','初始代价','新代价','阻尼','归一化梯度','接受'],trace)
    table(out/'自由交会标定迭代.csv',['迭代','试探','初始代价','新代价','阻尼','归一化梯度','接受'],base_trace)
    with (out/'camera_models.npz').open('xb') as fp:
        np.savez(fp,T_static=calib.T,K_static=calib.K,distortion_static=calib.d,
                 T=T,K=corrected.K,distortion=corrected.d,T_base=tb,external_from_base=transform,
                 cameras=calib.cameras,training_frames=FRAMES[f],training_markers=m,training_inputs=dynamic,
                 held=held,landmarks=landmarks,repeat=repeat,ground_external=X1[:nsite],
                 ground_base=xyz_base,anchors=np.array(names),fixed=fixed,turned=turned,
                 training_free_xyz=free_xyz,training_direct_xyz=X1[nsite:],**extra)
    print('联合标定开发段',details['dynamic_after'],'场地复测',details['repeated_scene_after'],flush=True)
    return corrected,extra['body']


def compare_direct(out):
    # 两组成像几何使用完全相同的最终有效像点，不将模板或弹性求解出的空间位置写入正式测量表。
    with np.load(out/'camera_models.npz') as calib:
        t,p=calib['free_T'],calib['free_P']
    with np.load(out/'measurements.npz') as raw:
        obs=raw['obs'].transpose(0,2,1,3)
        X=raw['xyz']
        e=raw['error_px']
        f=raw['frames']
    xf,ef=triangulate(obs,t,p)
    if not np.array_equal(np.isfinite(X),np.isfinite(xf)):
        raise ArithmeticError('同像点自由交会的支撑范围发生变化')
    diff=np.linalg.norm(X-xf,axis=-1)*1000.
    with (out/'camera_effect.npz').open('xb') as fp:
        np.savez(fp,frames=f,xyz_free=xf,xyz_direct=X,error_free=ef.transpose(0,2,1),
                 error_direct=e,displacement_mm=diff)
    save(out/'camera_effect.json',dict(free=score(ef),direct=score(e),displacement_mm=score(diff),
         note='同一组最终原图像点，分别采用完全自由几何和带形变模型标定的相机，逐时刻独立交会。两组世界坐标差是模型敏感性。'))
