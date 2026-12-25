"""由独立标定时间段内的多机三角测量估计刚体。参考中心为主翼两点中点。"""
from geometry import *
import sys
def to_body(X):
    origin=X[:,:2].mean(1)
    right=X[:,1]-X[:,0]
    right/=np.linalg.norm(right,axis=1,keepdims=True)
    down=np.cross(origin-X[:,2:].mean(1),right)
    down/=np.linalg.norm(down,axis=1,keepdims=True)
    axes=np.stack([np.cross(right,down),right,down],axis=1)
    return (X-origin[:,None])@axes.transpose(0,2,1)
def estimate(T,P,obs,val):
    x=obs[~val].transpose(0,2,1,3)
    X,e=triangulate(x,T,P)
    use=np.isfinite(X).all((1,2))
    samples=to_body(X[use])
    if len(samples)<10:raise ValueError('标定段四点不足')
    # 每个时刻先独立建体系，再以逐坐标中位数减少测量噪声对模板的影响。
    body=np.median(samples,0)
    print('body',len(samples),body.round(5))
    print('shape RMS mm',np.sqrt(np.mean((samples-body)**2,(0,1)))*1000)
    return body
def camera(P):
    f,cx,cy,k=P
    return np.array([[f,0,cx],[0,f,cy],[0,0,1.]]),np.array([k,0,0,0.])
def pnp(X,y,T,P):
    K,d=camera(P)
    n,rvec,tvec,err=cv2.solvePnPGeneric(X,y,K,d,flags=cv2.SOLVEPNP_SQPNP)
    for i in range(n):
        R=T[:,:3].T@cv2.Rodrigues(rvec[i])[0]
        t=T[:,:3].T@(tvec[i].ravel()-T[:,3])
        yield np.column_stack((R,t))
def rigid(X,A):
    return X@A[:,:3].T+A[:,3]
def rigid3d(X,Y):
    u,s,vt=np.linalg.svd((X-X.mean(0)).T@(Y-Y.mean(0)))
    R=vt.T@np.diag([1.,1.,np.linalg.det(vt.T@u.T)])@u.T
    return np.column_stack((R,Y.mean(0)-R@X.mean(0)))
def angles(A):
    # 机体 x向前、y向右、z向下。世界系的 X、-Y、-Z 构成水平右手基。
    # 欧拉角 ZYX，正偏航向右，正俯仰机头上抬，正横滚右翼下沉。
    return Rotation.from_matrix(np.diag([1.,-1.,-1.])@A[:,:3]).as_euler('ZYX',degrees=True)[::-1]
def optimize(X,x,T,P,pose):
    # 左乘局部旋转增量，规避飞机翻转至正负180度时的角度不连续。
    def at(q):
        return np.column_stack((Rotation.from_rotvec(q[:3]).as_matrix()@pose[:,:3],q[3:]+pose[:,3]))
    mask=np.isfinite(x[:,:,0])
    def err(q):
        y=project(rigid(X,at(q)),T,P)[0].transpose(1,0,2)
        return (y[mask]-x[mask]).ravel()
    if mask.sum()<4 or mask.any(0).sum()<3:return None
    res=least_squares(err,np.zeros(6),method='lm',ftol=1e-9,xtol=1e-9,gtol=1e-9,max_nfev=50)
    if not res.success or np.linalg.matrix_rank(res.jac)<6:return None
    A=at(res.x)
    y,z=project(rigid(X,A),T,P)
    if np.any(z.T[mask]<=0):return None
    J=res.jac
    # 单像素独立测量噪声下的线性传播，仅表示几何敏感性。
    cov=np.linalg.inv(J.T@J)
    sens=np.sqrt(np.diag(cov))
    e=np.linalg.norm(res.fun.reshape(-1,2),axis=1)
    return A,e,sens
def seed_from_obs(X,x,T,P):
    w,e=triangulate(x.transpose(1,0,2),T,P)
    use=np.isfinite(w[:,0])
    if use.sum()>=3:return rigid3d(X[use],w[use])
    seeds=[]
    for c in range(4):
        if np.isfinite(x[c]).all():
            seeds.extend(pnp(X,x[c],T[c],P[c]))
    if not seeds:return None
    def cost(A):
        y,z=project(rigid(X,A),T,P)
        return np.nansum((x-y.transpose(1,0,2))**2)
    return min(seeds,key=cost)
if __name__=='__main__':
    data=np.load(sys.argv[1])
    T,P=data['T'],data['P']
    a=legacy()
    X=estimate(T,P,a,validation_frames())
    errors=[];details=[];sens=[];sides=[]
    for i,x in enumerate(a):
        if not np.isfinite(x).any():continue
        seed=seed_from_obs(X,x,T,P)
        if seed is None:continue
        sol=optimize(X,x,T,P,seed)
        if sol is None:continue
        A,e,u=sol
        errors.extend(e)
        sides.extend(((centers(T)-A[:,3])@A[:,2])[np.isfinite(x).any((1,2))])
        details.append(e.max());sens.append(u)
    print('body errors',stats(np.array(errors)),stats(np.array(details)))
    print('sides',stats(np.array(sides)))
    print('sensitivity',np.round(np.percentile(sens,[50,90,95,99],axis=0)*1000,3))
