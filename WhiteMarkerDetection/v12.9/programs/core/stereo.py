"""在所有参加交会的原始像点上做等权最小二乘。每个假设独立判定可观测性和收敛。"""
import numpy as np
from field_calibration import rays,distortion

def intersect(obs,T,P):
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
