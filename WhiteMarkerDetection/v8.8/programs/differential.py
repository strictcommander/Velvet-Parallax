"""原重投影最小二乘问题的解析导数。采用与数值求导版本相同的旋转增量与观测顺序。"""
from body import *
class Linearization:
    def __init__(self,X,x,T,P,pose):
        self.camera,self.mark=np.where(np.isfinite(x[:,:,0]))
        self.reference=x[self.camera,self.mark]
        self.samples=(X@pose[:,:3].T)[self.mark]
        self.A=pose
        self.R=T[self.camera,:,:3]
        self.t=T[self.camera,:,3]
        self.p=P[self.camera]
        if P.shape[1]!=5:raise ValueError('需要 RADIAL 相机')
        self.last=None
    def at(self,q):
        return np.column_stack((cv2.Rodrigues(q[:3])[0]@self.A[:,:3],self.A[:,3]+q[3:]))
    def prepare(self,q):
        if self.last is not None and np.array_equal(q,self.last):return
        self.last=q.copy()
        rot,drot=cv2.Rodrigues(q[:3])
        self.rot_jac=drot.reshape(3,3,3)
        Y=self.samples@rot.T+(self.A[:,3]+q[3:])
        xyz=np.einsum('nij,nj->ni',self.R,Y)+self.t
        self.z=xyz[:,2]
        self.xy=xyz[:,:2]/self.z[:,None]
        self.radius=(self.xy*self.xy).sum(1)
        self.factor=1.+self.radius*(self.p[:,3]+self.radius*self.p[:,4])
    def residual(self,q):
        self.prepare(q)
        return (self.xy*(self.p[:,0]*self.factor)[:,None]+self.p[:,1:3]-self.reference).ravel()
    def derivative(self,q):
        self.prepare(q)
        # 对归一化坐标求径向畸变导数，再依次乘透视除法、世界到相机和局部旋转导数。
        slope=2.*(self.p[:,3]+2.*self.p[:,4]*self.radius)
        D=self.xy[:,:,None]*self.xy[:,None,:]*slope[:,None,None]
        D[:,0,0]+=self.factor;D[:,1,1]+=self.factor
        W=(self.R[:,:2]-self.xy[:,:,None]*self.R[:,2:3])*(self.p[:,0]/self.z)[:,None,None]
        translation=D@W
        rotation=translation@np.einsum('kij,nj->nik',self.rot_jac,self.samples)
        return np.concatenate([rotation,translation],axis=2).reshape(-1,6)
def analytic_pose(X,x,T,P,pose):
    system=Linearization(X,x,T,P,pose)
    if len(system.camera)<4 or len(set(system.mark))<3:return None
    result=least_squares(system.residual,np.zeros(6),jac=system.derivative,method='lm',ftol=1.e-9,xtol=1.e-9,gtol=1.e-9,max_nfev=50)
    if not result.success or np.linalg.matrix_rank(result.jac)<6:return None
    system.prepare(result.x)
    if np.any(system.z<=0):return None
    sensitivity=np.sqrt(np.diag(np.linalg.inv(result.jac.T@result.jac)))
    return system.at(result.x),np.linalg.norm(result.fun.reshape(-1,2),axis=1),sensitivity
