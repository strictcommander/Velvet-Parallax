"""离线从本轮场地影像求机位转角。独立勘测仅提供光心和镜头模型。"""
from pathlib import Path
from time import perf_counter
import csv
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tracks import AIR as CAMS
from field_frames import exposures
from reconstruction import calibration, now, save


def plate(raw, camera, frames, coordinates, window=16):
    # 只对地标实际需要的邻域逐像素求时间中值，每处均取相同的 23 张独立曝光。
    if len(frames)!=23 or len(set(frames))!=23:
        raise ValueError('静态场景的曝光数不正确')
    origin=np.rint(coordinates).astype(int)-window
    size=2*window+1
    if np.any(origin<0) or np.any(origin+size>[4096,3000]):
        raise ValueError('地标邻域超出原图范围')
    stack=np.empty((len(origin),size,size,len(frames)),np.uint8)
    import struct
    for j,f in enumerate(frames):
        path=raw/camera/f'frame_{f:06d}.bmp'
        with path.open('rb') as fp:
            raw_header=fp.read(1078)
        header=struct.unpack_from('<2sI4xIIiiHHI',raw_header)
        if header!=(b'BM',1078+4096*3000,1078,40,4096,3000,1,8,0) or path.stat().st_size!=header[1]:
            raise IOError('固定点输入图规格错误')
        if not (np.frombuffer(raw_header,np.uint8,offset=54).reshape(256,4)[:,:3]==np.arange(256)[:,None]).all():
            raise IOError('固定点输入图灰度表错误')
        image=np.memmap(path,mode='r',dtype=np.uint8,offset=1078,shape=(3000,4096))[::-1]
        for k,(x,y) in enumerate(origin):
            stack[k,:,:,j]=image[y:y+size,x:x+size]
    stack.partition(11,axis=-1)
    return origin,np.ascontiguousarray(stack[...,11])


def write_table(path,header,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(header.split(','))
        w.writerows(rows)

def centers(T):
    return -(T[:,:,:3].transpose(0,2,1)@T[:,:,3,None])[...,0]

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
    for c,p in enumerate(P):
        use=visible[:,c]
        if use.any():uv[use,c]=points(flat[use,c],p)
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

def load_landmarks(landmarks):
    spec = Path(landmarks).resolve(strict=True)
    cfg=json.loads(spec.read_text(encoding='utf-8-sig'))
    cams=cfg['cameras']
    if not set(CAMS).issubset(cams):raise ValueError('请用 --landmarks 提供当前每一机位的固定点物理编号及量测初值')
    if not set(cfg['reoriented']).issubset(cams):raise ValueError('转向相机未在地标表中定义')
    names=sorted(set().union(*(cams[cam].keys() for cam in CAMS)))
    init=np.full((len(names),len(CAMS),2),np.nan)
    for j,cam in enumerate(CAMS):
        for k,v in cams[cam].items():
            if not k.startswith(('孔','格')) or np.shape(v)!=(2,) or not np.isfinite(v).all() or np.any(np.array(v)<16) or np.any(np.array(v)>=[4080,2984]):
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
        raise ArithmeticError(('基座孔未可靠定位',uv))
    return np.array([x0,y0])+s.x[:2]

def locate(raw,names,init,frames):
    out=init.copy()
    for c,cam in enumerate(CAMS):
        valid=np.flatnonzero(np.isfinite(init[:,c,0]))
        origins,planes=plate(raw,cam,frames,init[valid,c])
        for i,offset,im in zip(valid,origins,planes,strict=True):
            v=init[i,c]-offset
            if names[i].startswith('孔'):
                out[i,c]=hole(im,v)+offset
            else:
                xy=np.array([v],dtype=np.float32)
                corner=cv2.cornerSubPix(im,xy,(5,5),(-1,-1),(3,80,1.e-5))[0]
                if np.any(abs(corner-v)>5):raise ArithmeticError(('格点超出局部搜索区',cam,names[i]))
                out[i,c]=corner+offset
        obs=out[valid,c]
        if len(np.unique(obs,axis=0))!=len(obs):raise ArithmeticError('重复匹配到同一固定点')
    return out


def initialise(T,P,x,turned):
    # 首先仅用方向未大变的机位交会。以共同固定点的两组单位向量求旋转初值。
    C=centers(T)
    R=T[:,:,:3].copy()
    y=x.copy();y[:,turned]=np.nan
    X,_=triangulate(y,T,P)
    for j in np.flatnonzero(turned):
        idx=np.isfinite(X[:,0])&np.isfinite(x[:,j,0])
        if idx.sum()<3:raise ValueError(('独立参考机位交会可见的固定点不足三个',CAMS[j]))
        source=X[idx]-C[j]
        target=np.column_stack((points(x[idx,j],P[j]),np.ones(idx.sum())))
        normalized=lambda z:z/np.linalg.norm(z,axis=1,keepdims=True)
        R[j]=Rotation.align_vectors(normalized(target),normalized(source))[0].as_matrix()
    return extrinsics(R,C)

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

def world(X,names,T):
    # 地面基准为四个螺孔的中心面。X 轴沿孔0→孔1及孔3→孔2平均，Z 轴朝向相机侧，Y 按右手系。
    a,b,c,d=[X[names.index('孔'+str(j))] for j in range(4)]
    corners=np.array([a,b,c,d])
    origin=corners.mean(0)
    _,s,v=np.linalg.svd(corners-origin)
    if s[1]<np.finfo(float).eps*s[0]*4:raise ArithmeticError('基准点共线')
    z=v[2]
    if (centers(T).mean(0)-origin)@z<0:z=-z
    y=np.cross(z,b-a+c-d)
    y/=np.linalg.norm(y)
    R=np.stack((np.cross(y,z),y,z))
    A=np.eye(4)
    A[:3,:3]=R.T;A[:3,3]=origin
    return T@A,A

def comparable(e):
    return stats(e[np.isfinite(e)])

def current(raw, camera_source, landmarks, destination, fold=2):
    start = perf_counter()
    started = now()
    out = Path(destination)/'field'
    out.mkdir()
    source = calibration(camera_source, CAMS)
    if any(size != (4096, 3000) for size in source.size):
        raise ValueError('场地标定要求 4096 × 3000 原图')
    T = source.T
    P = np.column_stack((source.K[:,0,0], source.K[:,1,1], source.K[:,:2,2], source.d))
    frames = exposures(fold)
    names,init,cfg = load_landmarks(landmarks)
    camera_frame(T,P)
    if not set(['孔0','孔1','孔2','孔3']).issubset(names):raise ValueError('本地基准需要顺序标明共同基座的四个螺孔')
    turned=np.isin(CAMS,cfg['reoriented'])
    x=locate(Path(raw),names,init,frames[::2])
    b=locate(Path(raw),names,init,frames[1::2])
    coarse=initialise(T,P,x,turned)
    t=orient(coarse,P,x)
    camera_frame(t,P)
    X,e=triangulate(x,t,P)
    check=project(X,t,P)[0]
    err=np.linalg.norm(check-b,axis=-1)
    if not np.array_equal(np.isfinite(e),np.isfinite(x[...,0])):raise ArithmeticError('观测数量不符')
    tb,A=world(X,names,t)
    camera_frame(tb,P)
    local=(X-A[:3,3])@A[:3,:3]
    np.testing.assert_allclose(project(local,tb,P)[0],check,rtol=0,atol=1.e-8)
    # 交叉核验按实体划分，整列角点在标定前完全拿掉，再用该点本身的双机或多机像素做独立交会。
    fold=np.empty(len(names),int)
    for j,tag in enumerate(names):
        group=[k for k,z in enumerate(names) if z[0]==tag[0]]
        fold[j]=group.index(j)%4
    cv=np.full_like(err,np.nan)
    for j in range(4):
        use=fold!=j
        warm=initialise(T,P,x[use],turned)
        p=orient(warm,P,x[use])
        cv[~use]=triangulate(b[~use],p,P)[1]
    if not np.array_equal(np.isfinite(cv),np.isfinite(e)):raise ArithmeticError('留出标定点数量不符')
    np.savez(out/'cameras.npz',T=t,P=P,cameras=np.array(CAMS),T_base=tb,external_from_base=A,
        coordinate_system='external_survey',T_initial=T,T_coarse=coarse,anchors=np.array(names),xyz=X,xyz_base=local,obs_A=x,obs_B=b)
    save(out/'configuration.json',dict(input=str(raw),subset_A=frames[::2],subset_B=frames[1::2],camera_source=str(camera_source),landmark_source=str(landmarks),landmarks=cfg))
    rows=[]
    for j,c in np.argwhere(np.isfinite(x[...,0])):
        rows.append([names[j],CAMS[c],*init[j,c],*x[j,c],*b[j,c],*X[j],*local[j],e[j,c],err[j,c],fold[j],cv[j,c]])
    write_table(out/'固定场景标定.csv','编号,相机,种子x,种子y,Ax,Ay,Bx,By,外部X_m,外部Y_m,外部Z_m,基座X_m,基座Y_m,基座Z_m,A拟合_px,B复测_px,折号,整点留出B交会_px',rows)
    summary=dict(cameras=list(CAMS),landmarks=len(names),orientation_change_deg=np.degrees(Rotation.from_matrix(t[:,:,:3]@T[:,:,:3].transpose(0,2,1)).magnitude()).tolist(),
        A_fit=comparable(e),B_repeat=comparable(err),B_held_landmark=comparable(cv),
        base_heights_mm=[float(1000*local[names.index('孔'+str(j)),2]) for j in range(4)],
        coordinate_system='T 对应外部标定坐标，T_base 对应四孔中心的基座局部系。米制尺度与光心固定假设依赖独立实测基线。',
        started=started,finished=now(),seconds=perf_counter()-start,
        offline=True,raw_images=len(frames)*len(CAMS))
    save(out/'固定场景标定.json',summary)
    source.T=t
    return source
