"""用开发段独立曝光测量固定地标，外部勘测提供尺度。"""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from calibration_io import save
from source import bitmap,image_path

def plate(raw, camera, frames, coordinates, sensor, window=16):
    if not len(frames) or not len(frames)%2 or len(frames)!=len(set(frames)):
        raise ValueError('场地测量需要不重复的奇数张图')
    origin=np.rint(coordinates).astype(int)-window
    size=2*window+1
    if np.any(origin<0) or np.any(origin+size>sensor):
        raise ValueError('地标邻域超出原图范围')
    stack=np.empty((len(origin),size,size,len(frames)),np.uint8)
    for j,f in enumerate(frames):
        image=bitmap(image_path(raw,camera,f),sensor)
        for k,(u,v) in enumerate(origin):
            stack[k,:,:,j]=image[v:v+size,u:u+size]
    mid=len(frames)//2
    stack.partition(mid,axis=-1)
    return origin,np.ascontiguousarray(stack[...,mid])

def centers(T):
    return -(T[:,:,:3].transpose(0,2,1)@T[:,:,3,None])[...,0]

def points(uv,p):
    p=np.asarray(p,dtype=float)
    if p.shape!=(9,):
        raise ValueError('镜头参数维数无效')
    pixel=np.asarray(uv,dtype=float).reshape(-1,2)
    return points_by_camera(pixel,p[None],np.zeros(len(pixel),np.intp))

def points_by_camera(pixel,P,camera):
    """把同批像点合并做牛顿迭代，每个机位单独决定结束时刻。"""
    pixel=np.asarray(pixel,dtype=float)
    P=np.asarray(P,dtype=float)
    camera=np.asarray(camera)
    if (P.ndim!=2 or P.shape[1]!=9 or pixel.shape!=(len(camera),2) or
            camera.ndim!=1 or camera.dtype.kind not in 'iu' or (camera<0).any() or (camera>=len(P)).any() or
            not np.isfinite(pixel).all() or not np.isfinite(P).all() or np.any(P[:,:2]<=0)):
        raise ValueError('镜头、机位或像素输入无效')
    if not len(pixel):return pixel.copy()
    p=P[camera]
    target=(pixel-p[:,2:4])/p[:,:2]
    xy=target.copy()
    k1,k2,a,b,k3=p[:,4:].T
    error=np.empty(len(P))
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
        # 每台相机取全部像素、两个方向的最大残差。已达标机位保持原值。
        error.fill(0.)
        np.maximum.at(error,camera,np.maximum(np.abs(ex)*p[:,0],np.abs(ey)*p[:,1]))
        if np.all(error<1.e-9):return xy
        step=np.column_stack((w*ex-v*ey,u*ey-v*ex))/det[:,None]
        np.subtract(xy,step,out=xy,where=(error[camera]>=1.e-9)[:,None])
    raise ArithmeticError('镜头反畸变未收敛')

def camera_frame(T,P):
    if T.ndim!=3 or len(T)<2 or T.shape[1:]!=(3,4) or P.shape!=(len(T),9) or not np.isfinite(T).all() or not np.isfinite(P).all():
        raise ValueError('相机模型维数或数值无效')
    if np.any(P[:,:2]<=0):raise ValueError('焦距必须为正')
    R=T[:,:,:3]
    np.testing.assert_allclose(R@R.transpose(0,2,1),np.tile(np.eye(3),(len(T),1,1)),atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(R),np.ones(len(T)),atol=1e-8)

def distortion(V,p,jac=False,*,lens_jac=True):
    z=V[...,2:3]
    xy=V[...,:2]/z
    x,y=np.moveaxis(xy,-1,0)
    r=x*x+y*y
    k1,k2,a,b,k3=np.moveaxis(p[...,4:],-1,0)
    q=1+r*(k1+r*(k2+r*k3))
    u=x*q+2*a*x*y+b*(r+2*x*x)
    v=y*q+2*b*x*y+a*(r+2*y*y)
    focal=p[...,:2]
    pixel=np.stack((u,v),axis=-1)*focal+p[...,2:4]
    if not jac:return pixel
    # 投影对相机坐标和九个镜头参数的解析导数。
    m=2*(k1+r*(2*k2+3*r*k3))
    c=m*x*y+2*a*x+2*b*y
    J=np.stack((q+m*x*x+2*a*y+6*b*x,c,c,q+m*y*y+6*a*y+2*b*x),axis=-1).reshape(*x.shape,2,2)
    D=J*focal[...,None]/z[...,None]
    G=np.concatenate((D,-D@xy[...,None]),axis=-1)
    if not lens_jac:return pixel,G,None
    H=np.zeros((*x.shape,2,9))
    H[...,0,0]=u;H[...,1,1]=v
    H[...,0,2]=1.;H[...,1,3]=1.
    H[...,0,4:]=np.stack((x*r,x*r*r,2*x*y,r+2*x*x,x*r*r*r),-1)*focal[...,0,None]
    H[...,1,4:]=np.stack((y*r,y*r*r,r+2*y*y,2*x*y,y*r*r*r),-1)*focal[...,1,None]
    return pixel,G,H

def project(X,T,P):
    V=np.einsum('...j,cij->...ci',X,T[:,:,:3])+T[:,:,3]
    return distortion(V,P),V[...,2]

def rays(obs,P):
    flat=np.asarray(obs,dtype=float).reshape(-1,len(P),2)
    visible=np.isfinite(flat[...,0])
    if np.isinf(flat).any() or np.any(np.isfinite(flat[...,1])!=visible):
        raise ValueError('缺失观测应整对为 NaN')
    uv=np.zeros_like(flat)
    camera=np.nonzero(visible)[1]
    uv[visible]=points_by_camera(flat[visible],P,camera)
    return uv,visible

def triangulate(obs,T,P):
    # 每行独立求点，少于两机没有可测深度，不对其补值。
    C=len(T)
    if C<2 or len(P)!=C or obs.shape[-2:]!=(C,2):raise ValueError('观测和机位数不一致或不足双机')
    xy=np.asarray(obs,dtype=float).reshape(-1,C,2)
    uv,seen=rays(xy,P)
    active=seen.sum(1)>=2
    X=np.full((len(xy),3),np.nan)
    if active.any():
        use=seen[active]
        A=T[None,:,:2,:]-uv[active,...,None]*T[None,:,2:3,:]
        A[~use]=0.
        u,s,v=np.linalg.svd(A.reshape(-1,2*C,4),full_matrices=False)
        if np.any(s[:,2]<=np.finfo(float).eps*2*C*s[:,0]) or np.any(np.abs(v[:,-1,3])<=np.finfo(float).eps):
            raise ArithmeticError('相机射线退化，不足以测定三维点')
        Y=v[:,-1,:3]/v[:,-1,3:]
        for _ in range(32):
            V=np.einsum('nj,cij->nci',Y,T[:,:,:3])+T[:,:,3]
            if np.any(V[...,2][use]<=0):raise ArithmeticError('对应射线在相机后方相交')
            V[~use]=np.array([0.,0.,1.])
            y,G,_=distortion(V,P,True)
            J=G@T[:,:,:3]
            J[~use]=0.
            residual=xy[active]-y
            residual[~use]=0.
            j=J.reshape(-1,2*C,3)
            left=j.transpose(0,2,1)
            delta=np.linalg.solve(left@j,left@residual.reshape(-1,2*C,1))[...,0]
            Y+=delta
            if np.max(np.abs(delta))<1.e-10:break
        else:raise ArithmeticError('原图重投影最小二乘未收敛')
        X[active]=Y
    pred,z=project(X,T,P)
    errors=np.linalg.norm(pred-xy,axis=-1)
    if not np.array_equal(np.isfinite(errors),active[:,None]&seen):raise ArithmeticError('重建数量与观测不符')
    return X.reshape(*obs.shape[:-2],3),errors.reshape(*obs.shape[:-1])

def extrinsics(R,C):
    return np.concatenate((R,-R@C[...,None]),axis=2)

def stats(d):
    a=np.asarray(d,dtype=float)
    if not np.isfinite(a).all():raise ValueError('统计时出现缺失值')
    if not len(a):return {'count':0}
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),
                max=float(np.max(a)),rms=float(np.sqrt((a*a).mean())),within1=int((a<=1).sum()),within5=int((a<=5).sum()))

def load_landmarks(landmarks,CAMS,sizes):
    spec = Path(landmarks).resolve(strict=True)
    cfg=json.loads(spec.read_text(encoding='utf-8-sig'))
    cams=cfg['cameras']
    if not set(CAMS).issubset(cams):raise ValueError('请用 --landmarks 提供当前每一机位的固定点物理编号及量测初值')
    if not set(cfg['reoriented']).issubset(cams):raise ValueError('转向相机未在地标表中定义')
    names=sorted(set().union(*(cams[cam].keys() for cam in CAMS)))
    init=np.full((len(names),len(CAMS),2),np.nan)
    for j,cam in enumerate(CAMS):
        for k,v in cams[cam].items():
            if not k.startswith(('孔','格')) or np.shape(v)!=(2,) or not np.isfinite(v).all() or np.any(np.array(v)<16) or np.any(np.array(v)>=np.array(sizes[j])-16):
                raise ValueError((cam,k,v))
            init[names.index(k),j]=v
    if np.any(np.isfinite(init[...,0]).sum(1)<2):
        raise ValueError('固定点编号存在单机观测，需提供多机同名物点')
    return names,init,cfg

def hole(im,uv):
    # 在独立孔位局部拟合倾斜亮度面和负极性椭圆高斯，中心是两个待估平移量。
    x0,y0=np.rint(uv).astype(int)
    patch=im[y0-7:y0+8,x0-9:x0+10].astype(float)
    y,x=np.indices(patch.shape,dtype=float)-np.array([7,9])[:,None,None]
    def f(u):
        px,py,sx,sy,k,u0,ux,uy,contrast=u
        dx=(x-px)/sx;dy=(y-py-k*(x-px))/sy
        z=np.exp(-.5*(dx*dx+dy*dy))
        return (u0+ux*x+uy*y+contrast*z-patch).ravel()
    s=least_squares(f,[0.,0.,4.,2.5,0.,np.mean(patch),0.,0.,-np.ptp(patch)],
        bounds=([-4,-4,1.,1.,-1.,0,-20,-20,-255],[4,4,6.,5.,1.,255,20,20,0]))
    if not s.success or np.any(s.active_mask) or np.linalg.matrix_rank(s.jac)<len(s.x):
        return None
    return np.array([x0,y0])+s.x[:2]

def locate(raw,names,init,frames,CAMS,sizes):
    # 每个地标与相机单独判断。清单初值仅定义取样窗口，不能直接写入观测。
    out=np.full_like(init,np.nan)
    reasons=[]
    for c,cam in enumerate(CAMS):
        valid=np.flatnonzero(np.isfinite(init[:,c,0]))
        if not len(valid):
            raise ValueError(f'相机缺少独立场地测量 {cam}')
        origins,planes=plate(raw,cam,frames,init[valid,c],sizes[c])
        for i,offset,im in zip(valid,origins,planes,strict=True):
            v=init[i,c]-offset
            if names[i].startswith('孔'):
                point=hole(im,v)
                if point is None:
                    reasons.append(dict(camera=cam,landmark=names[i],reason='孔位局部拟合未收敛、触界或投影秩不足'))
                    continue
            else:
                xy=np.array([v],dtype=np.float32)
                point=cv2.cornerSubPix(im,xy,(5,5),(-1,-1),(3,80,1.e-5))[0]
                if not np.isfinite(point).all() or np.any(abs(point-v)>5):
                    reasons.append(dict(camera=cam,landmark=names[i],reason='格点未在独立窗口内确定'))
                    continue
            out[i,c]=point+offset
        obs=out[np.isfinite(out[:,c,0]),c]
        if len(np.unique(obs,axis=0))!=len(obs):
            raise ArithmeticError('重复匹配到同一固定点')
    return out,reasons


def initialise(T,P,x,turned,CAMS):
    # 固定光心提供基线。固定机观测射线和两光心张成极平面，转向机中的同名像点也必须落在该平面内。
    # 每个相机对都能贡献约束，不要求地标先在另两台固定机直接测深。只作方向初值，随后原图联合重估。
    C=centers(T)
    R=T[:,:,:3].copy()
    uv,seen=rays(x,P)
    unit=np.concatenate([uv,np.ones_like(uv[...,:1])],axis=2)
    reports=[]
    for j in np.flatnonzero(turned):
        normals=[];target=[];links=[]
        for c in np.flatnonzero(~turned):
            which=seen[:,j]&seen[:,c]
            if not which.any():
                continue
            rays_world=unit[which,c]@R[c]
            n=np.cross(C[c]-C[j],rays_world)
            norms=np.linalg.norm(n,axis=1)
            if np.any(norms<=np.finfo(float).eps):
                raise ArithmeticError('基线与参考射线共线，无法确定极平面')
            normals.extend(n/norms[:,None])
            target.extend(unit[which,j])
            links.extend([[int(c),int(k)] for k in np.flatnonzero(which)])
        if len(normals)<3:
            raise ValueError(f'{CAMS[j]} 独立极平面约束不足')
        normals=np.array(normals)
        target=np.array(target)
        target/=np.linalg.norm(target,axis=1)[:,None]
        def residual(delta):
            current=Rotation.from_rotvec(delta).as_matrix()@T[j,:,:3]
            return (target*(normals@current.T)).sum(1)
        fit=least_squares(residual,np.zeros(3),method='lm',x_scale='jac',max_nfev=128)
        if not fit.success or np.linalg.matrix_rank(fit.jac)!=3:
            raise ArithmeticError(f'{CAMS[j]} 场地转角不可辨或极平面求解失败')
        R[j]=Rotation.from_rotvec(fit.x).as_matrix()@T[j,:,:3]
        reports.append(dict(camera=CAMS[j],source_camera_and_landmark=links,
                            singular=np.linalg.svd(fit.jac,compute_uv=False).tolist(),
                            error_sine_rms=float(np.sqrt(np.mean(fit.fun**2)))))
    return extrinsics(R,C),reports


def orient(T,P,x):
    # 光心取外部勘测值，未知量为每台相机转角及非共线地标三维位置。
    C=centers(T)
    if np.linalg.matrix_rank(C-C.mean(axis=0))<2:raise ValueError('纯光心转角校正至少需三个不共线的光心')
    i,c=np.nonzero(np.isfinite(x[...,0]))
    X,_=triangulate(x,T,P)
    n=3*len(C)
    if not np.isfinite(X).all() or 2*len(i)<n+X.size:raise ValueError('多机约束不足或三角点不可测')
    def decode(u):
        return Rotation.from_rotvec(u[:n].reshape(-1,3)).as_matrix()@T[:,:,:3],X+u[n:].reshape(-1,3)
    def residual(u):
        R,Y=decode(u)
        V=(R[c]@(Y[i]-C[c])[...,None])[...,0]
        return (distortion(V,P[c])-x[i,c]).ravel()
    sol=least_squares(residual,np.zeros(n+X.size),method='lm',max_nfev=100,x_scale='jac')
    if not sol.success or np.linalg.matrix_rank(sol.jac)!=len(sol.x):raise ArithmeticError('固定点约束不足或转角求解未收敛')
    R,Y=decode(sol.x)
    t=extrinsics(R,C)
    if np.any(project(Y,t,P)[1][i,c]<=0):raise ArithmeticError('固定点位于相机后方')
    return t


def exposures(dev):
    # 每组至多23次独立曝光，取不超过给定帧数的最大奇数，以保持逐像素中值为真实观测。
    n = min(23,len(dev)//2)
    n -= int(n%2==0)
    if n<1:
        raise ValueError("开发时段不足两次独立场地曝光")
    ids = np.rint(np.linspace(0,len(dev)-1,n*2)).astype(int)
    if len(set(ids))!=len(ids):
        raise ArithmeticError("场地采样重复")
    return tuple(int(dev[k]) for k in ids)

def scene(root, cameras, frames, held, original, landmarks, out):
    field=out/'field'
    field.mkdir()
    names,init,cfg=load_landmarks(landmarks,cameras,original.size)
    turned=np.isin(cameras,cfg['reoriented'])
    moving=tuple(int(k) for k in np.flatnonzero(turned))
    T,P=original.compact()
    camera_frame(T,P)
    C=centers(T)[~turned]
    if len(C)<3 or np.linalg.matrix_rank(C-C.mean(0))<2:
        raise ValueError("至少需要三个不共线的未转向测站提供尺度")
    times=exposures(frames[~held])
    first,missingA=locate(root,names,init,times[::2],cameras,original.size)
    second,missingB=locate(root,names,init,times[1::2],cameras,original.size)
    expected=int(np.isfinite(init[...,0]).sum())
    counts=[int(np.isfinite(z[...,0]).sum()) for z in (first,second)]
    if counts!=[expected-len(missingA),expected-len(missingB)]:
        raise ArithmeticError('未解地标记录与配置数量不一致')
    save(field/'地标可观测性.json',dict(configured_per_group=expected,observed=counts,
         first_unobserved=missingA,second_unobserved=missingB,landmarks=names,cameras=cameras))
    support=np.isfinite(first[...,0]).sum(1)
    if (support<2).any():
        raise ValueError(('缺少多机支撑的地标，停止标定',[names[i] for i in np.flatnonzero(support<2)]))
    coarse,epipolar=initialise(T,P,first,turned,cameras)
    save(field/'极平面初值.json',dict(landmarks=names,cameras=cameras,turns=epipolar))
    current=orient(coarse,P,first)
    camera_frame(current,P)
    X,d=triangulate(first,current,P)
    projected=project(X,current,P)[0]
    repeat=np.linalg.norm(projected-second,axis=-1)
    if not np.array_equal(np.isfinite(d),np.isfinite(first[...,0])):
        raise ArithmeticError("地标交会有未解项")
    with (field/'calibration.npz').open('xb') as f:
        np.savez(f,T=current,P=P,T_initial=T,T_coarse=coarse,cameras=cameras,
                 turned=turned,landmarks=names,training=first,repeat=second,
                 ground_xyz_m=X,within_fit_px=d,second_px=repeat,frames=times)
    save(field/'scene.json',dict(training=times[::2],repeat=times[1::2],turned=cfg['reoriented'],
        n_landmarks=len(names),residual=stats(d[np.isfinite(d)]),remeasure=stats(repeat[np.isfinite(repeat)]),
        note='外部勘测坐标系。两组地标曝光互不重叠，静态场地复测不代表动态亮孔真值。'))
    return current,P,first,moving
