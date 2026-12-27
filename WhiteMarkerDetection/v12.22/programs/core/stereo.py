"""以原图像素为观测，几何匹配使用等权，定名和重建使用来自各观测的方向度量。每个假设独立判定可观测性和收敛。"""
import numpy as np
from field_calibration import rays,distortion

def intersect(obs,T,P):
    """对标定选点与几何配对使用等权交会。"""
    return _solve(obs,T,P,None)

def directional(obs,T,P,information,noise):
    """度量只来自参加交会的像点，不填补缺少方向证据的观测。"""
    active=np.isfinite(obs[...,0])
    if information.shape!=(*active.shape,2,2) or not np.array_equal(active,np.isfinite(information).all((2,3))):
        raise ValueError('像点和方向矩阵的可见范围不一致')
    if not np.isnan(information[~active]).all():
        raise ValueError('未参加交会的相机带入了方向信息')
    z=information[active]
    if not np.array_equal(z,z.swapaxes(1,2)) or np.any(np.linalg.eigvalsh(z)<=0.):
        raise ValueError('交会方向矩阵不是对称正定矩阵')
    # 对称灰度差由两个采样点构成。用原窗口的灰度噪声估计两次独立采样的方差。
    # 此处只定义交会的相对权重，不把曲率当作实测定位误差的绝对标定。
    if noise.shape!=active.shape or not np.isnan(noise[~active]).all():
        raise ValueError('噪声记录与交会机位不一致')
    sigma=noise[active]
    if not np.isfinite(sigma).all() or (sigma<=0.).any():
        raise ValueError('参与交会的亮点缺少正的噪声尺度')
    metric=z/(2.*sigma*sigma)[:,None,None]
    if not np.isfinite(metric).all():
        raise ArithmeticError('噪声归一后的交会权重无效')
    L=np.zeros_like(information)
    L[active]=np.linalg.cholesky(metric).transpose(0,2,1)
    return _solve(obs,T,P,L)

def _solve(obs,T,P,L):
    n=len(obs)
    if obs.shape!=(n,len(T),2):
        raise ValueError('交会表必须为物点、机位、像素坐标三维数组')
    x,seen=rays(obs,P)
    if (seen.sum(axis=1)<2).any():
        raise ValueError('不足双机的点不允许调用测深')
    A=T[None,:,:2,:]-x[:,:,:,None]*T[None,:,2:3,:]
    A[~seen]=0.
    _,s,v=np.linalg.svd(A.reshape(n,-1,4),full_matrices=False)
    eps=np.finfo(float).eps
    valid=(s[:,2]>eps*2*len(T)*s[:,0])&(np.abs(v[:,-1,3])>eps)
    X=np.full((n,3),np.nan)
    X[valid]=v[valid,-1,:3]/v[valid,-1,3:]
    err=np.full((n,len(T)),np.nan)
    status=np.full(n,'射线退化',dtype='<U16')
    active=np.flatnonzero(valid)
    for _ in range(32):
        if not len(active):
            break
        z=np.einsum('nj,cij->nci',X[active],T[:,:,:3])+T[:,:,3]
        mask=seen[active]
        ok=((z[...,2]>0)|~mask).all(1)
        status[active[~ok]]='相机后方'
        active,z,mask=active[ok],z[ok],mask[ok]
        if not len(active):
            break
        z[~mask]=np.array([0.,0.,1.])
        pix,D,_=distortion(z,P,True,lens_jac=False)
        J=D@T[:,:,:3]
        J[~mask]=0.
        residual=obs[active]-pix
        residual[~mask]=0.
        if L is not None:
            left=L[active]
            J=left@J
            residual=(left@residual[...,None])[...,0]
        j=J.reshape(len(active),-1,3)
        H=j.transpose(0,2,1)@j
        b=(j.transpose(0,2,1)@residual.reshape(len(active),-1,1))
        full=np.linalg.matrix_rank(H)==3
        status[active[~full]]='投影秩不足'
        active=active[full]
        if not len(active):
            break
        step=np.linalg.solve(H[full],b[full])[...,0]
        X[active]+=step
        done=np.max(np.abs(step),axis=1)<1.e-10
        finish=active[done]
        if len(finish):
            z=np.einsum('nj,cij->nci',X[finish],T[:,:,:3])+T[:,:,3]
            mask=seen[finish]
            if ((z[...,2]<=0)&mask).any():
                raise ArithmeticError('末步未保留正深度')
            z[~mask]=np.array([0.,0.,1.])
            err[finish]=np.linalg.norm(distortion(z,P)-obs[finish],axis=-1)
            status[finish]='成功'
        active=active[~done]
    status[active]='未收敛'
    solved=status=='成功'
    X[~solved]=np.nan
    if not np.array_equal(seen&solved[:,None],np.isfinite(err)):
        raise ArithmeticError('交会掩码不一致')
    return X,err,status
