"""标定、三角测量与独立保留块残差。输出采用第一相机的右、前、上右手坐标系。"""
from tracks import *
import pycolmap as pc
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
def cams(path):
    r=pc.Reconstruction(path)
    if r.num_reg_images()!=4:raise ValueError('需要四个机位')
    q=sorted(r.images.values(),key=lambda i:i.name)
    assert [i.name.split('.')[0] for i in q]==CAMS
    T=np.array([i.cam_from_world().matrix() for i in q])
    P=np.array([i.camera.params for i in q])
    P[:,1:3]-=.5
    return T,P
def centers(T):
    return -np.einsum('aji,aj->ai',T[:,:,:3],T[:,:,3])
def world(T,prior):
    C=centers(T)
    Cp=[]
    for cam in CAMS:
        d=prior[cam]
        Cp.append(-np.array(d['R']).T@d['t']*d['meters_per_unit'])
    # 第一个相机对的安装间距为尺度参照，其他基线用于交叉检查。
    pairs=list(itertools.combinations(range(4),2))
    dist=lambda X:np.array([np.linalg.norm(X[i]-X[j]) for i,j in pairs])
    scale=(dist(Cp)/dist(C))[0]
    print('baseline_ref',dist(Cp).round(5),'baseline_now',(dist(C)*scale).round(5))
    Q=np.array([[1,0,0],[0,0,1],[0,-1,0.]])@T[0,:,:3]
    R=T[:,:,:3]@Q.T
    return np.concatenate((R,(-R@(Q@((C-C[0])*scale).T).T[:,:,None])),axis=-1),scale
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
def stats(d):
    a=d[np.isfinite(d)]
    return [len(a),*np.round(np.percentile(a,[50,90,95,99,100]),4).tolist()] if len(a)>0 else []
if __name__=='__main__':
    import sys
    x=legacy().transpose(0,2,1,3)
    val=validation_frames()
    for path in sys.argv[1:]:
        T,P=cams(path)
        T,scale=world(T,read_prior())
        X,e=triangulate(x,T,P)
        print(path, 'train',stats(e[~val]),'valid',stats(e[val]))
        for i,j in itertools.combinations(range(4),2):
            print('span',i,j,stats(np.linalg.norm(X[:,i]-X[:,j],axis=1)))
        print('camera centers',centers(T).round(4))
        loo=[]
        for c in range(4):
            u=x.copy()
            u[:,:,c]=np.nan
            pred=project(triangulate(u,T,P)[0],T,P)[0][:,:,c]
            loo.append(np.linalg.norm(pred-x[:,:,c],axis=-1))
        print('held_out_view',stats(np.stack(loo,2)[val]))
