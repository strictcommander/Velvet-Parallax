"""使用独立相机参数，在每一时刻的联合观测上进行像素重投影求解。"""
from tracks import *
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
def centers(T):
    return -np.einsum('aji,aj->ai',T[:,:,:3],T[:,:,3])

def lens(p):
    # SIMPLE_RADIAL 等同于 RADIAL 的 k2 恒为零。相机模型未声明时不推测参数。
    if len(p)==4:
        f,cx,cy,k1=p
        k2=0.
    elif len(p)==5:f,cx,cy,k1,k2=p
    else:raise ValueError('仅接受 SIMPLE_RADIAL 或 RADIAL 参数')
    return np.array([[f,0,cx],[0,f,cy],[0,0,1.]]),np.array([k1,k2,0.,0.])

def project(X,T,P):
    v=np.einsum('...j,cij->...ci',X,T[:,:,:3])+T[:,:,3]
    z=v[...,2]
    y=v[...,:2]/z[...,None]
    r2=(y*y).sum(-1)
    if P.shape==(4,4):rad=1+r2*P[:,3]
    elif P.shape==(4,5):rad=1+r2*(P[:,3]+r2*P[:,4])
    else:raise ValueError('四机的径向参数维度需要一致')
    return y*(P[:,0]*rad)[...,None]+P[:,1:3],z

def triangulate(x,T,P):
    # 保留每时刻不同视图的直接观测，不引入时间平滑或插值。
    shape=x.shape[:-2]
    x=x.reshape(-1,4,2)
    z=np.zeros((len(x),4,2),float)
    ok=np.isfinite(x).all(-1)
    for i,p in enumerate(P):
        K,d=lens(p)
        z[:,i]=cv2.undistortPoints(x[:,i].copy(),K,d).reshape(-1,2)
    X=np.full((len(x),3),np.nan)
    use=ok.sum(1)>=2
    if use.any():
        A=z[:,:,:,None]*T[:,None,2,:]-T[:,:2,:]
        A[~ok]=0
        V=np.linalg.svd(A[use].reshape(-1,8,4),full_matrices=False)[2][:,-1]
        finite=abs(V[:,3])>np.finfo(float).eps
        use[use]=finite
        X[use]=V[finite,:3]/V[finite,3:]
        # 只对相机前方且可三角化的点进行非线性优化。
        y0,d0=project(X,T,P)
        use&=~(ok&(d0<=0)).any(-1)
        X[~use]=np.nan
        # 高斯牛顿解最小像素重投影误差。
        for _ in range(8):
            if not use.any():break
            y,d=project(X[use],T,P)
            J=np.stack([(project(X[use]+delta,T,P)[0]-y)*1e6 for delta in np.eye(3)*1e-6],-1)
            J[~ok[use]]=0
            r=np.where(ok[use,:,None],x[use]-y,0)
            H=np.einsum('ncij,ncik->njk',J,J)
            good=np.linalg.matrix_rank(H)==3
            use[use]=good
            X[~use]=np.nan
            if not use.any():break
            dx=np.linalg.solve(H[good],np.einsum('ncij,nci->nj',J,r)[good,:,None])[...,0]
            X[use]+=dx
            if np.max(abs(dx))<1e-9:break
        else:
            X[np.flatnonzero(use)[np.max(abs(dx),axis=1)>1e-8]]=np.nan
    y,d=project(X,T,P)
    bad=(ok&(d<=0)).any(-1)
    X[bad]=np.nan
    err=np.linalg.norm(y-x,axis=-1)
    err[bad]=np.inf
    return X.reshape(*shape,3),err.reshape(*shape,4)
