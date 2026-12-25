"""以 COLMAP 为初值，检验各相机对及同一时间四机的联合几何。"""
from geometry import *
import sys
from scipy.optimize import least_squares
def solve(T0,P0,x,fit_intrinsic):
    # 先用对应关系标定相机，机体刚性不参与此步骤。
    # 相机0固定坐标系，相机0和1的基线长度固定，其他量自由。
    c0=centers(T0)
    L=np.linalg.norm(c0[1])
    a0=Rotation.from_matrix(T0[1:,:,:3]).as_rotvec()
    def unpack(q):
        C=c0.copy()
        C[1,1:]+=q[:2]
        C[1,0]=-np.sqrt(L*L-C[1,1:]@C[1,1:])
        C[2:]+=q[2:8].reshape(2,3)
        R=T0[:,:,:3].copy()
        R[1:]=Rotation.from_rotvec(a0+q[8:17].reshape(3,3)).as_matrix()
        P=P0.copy()
        if fit_intrinsic:P+=q[17:].reshape(4,4)*np.array([10.,3.,3.,.003])
        return np.concatenate([R,-R@C[:,:,None]],axis=2),P
    data=[]
    for i,j in itertools.combinations(range(4),2):
        a=x[:,:,i];b=x[:,:,j]
        keep=np.isfinite(a[...,0])&np.isfinite(b[...,0])
        data.append((i,j,a[keep],b[keep]))
    def rays(x,p):
        f,cx,cy,k=p
        u=cv2.undistortPoints(x,np.array([[f,0,cx],[0,f,cy],[0,0,1.]]),np.array([k,0.,0.,0.])).reshape(-1,2)
        return np.column_stack((u,np.ones(len(x))))
    def errors(q):
        T,P=unpack(q)
        err=[]
        for i,j,a,b in data:
            R=T[j,:,:3]@T[i,:,:3].T
            t=T[j,:,3]-R@T[i,:,3]
            E=np.cross(t[:,None],R,axis=0)
            u,v=rays(a,P[i]),rays(b,P[j])
            l=u@E.T;r=v@E
            e=(l*v).sum(1)/np.sqrt((l[:,:2]**2).sum(1)/P[j,0]**2+(r[:,:2]**2).sum(1)/P[i,0]**2)
            err.append(e)
        return np.hstack(err+[q[17:]*.65])
    res=least_squares(errors,np.zeros(33 if fit_intrinsic else 17),x_scale='jac',loss='soft_l1',f_scale=.5,ftol=1e-10,max_nfev=180)
    if not res.success:raise ArithmeticError(res.message)
    print('fit',res.nfev,res.cost)
    return unpack(res.x)
def score(T,P,x,tag):
    X,e=triangulate(x,T,P)
    print(tag,'重投影',stats(e),'基线',np.linalg.norm(centers(T)[3]-centers(T)[2]))
    edge=[]
    for c in range(4):
        obs=x.copy()
        obs[:,:,c]=np.nan
        y,z=project(triangulate(obs,T,P)[0],T,P)
        edge.append(np.linalg.norm(y[:,:,c]-x[:,:,c],axis=-1))
    print(tag,'留一机',stats(np.stack(edge)))
    for i,j in itertools.combinations(range(4),2):
        print('distance',i,j,stats(np.linalg.norm(X[:,i]-X[:,j],axis=1)))
def main(folder):
    t,p=cams(folder)
    t,factor=world(t,read_prior())
    x=legacy().transpose(0,2,1,3)
    val=validation_frames()
    for mode in (False,True):
        T,P=solve(t,p,x[~val],mode)
        print('intrinsics',P.round(5))
        score(T,P,x[val],str(mode))
        with (folder.parent/f'optimized-{int(mode)}.npz').open('xb') as f:np.savez(f,T=T,P=P)
if __name__=='__main__':main(Path(sys.argv[1]))
