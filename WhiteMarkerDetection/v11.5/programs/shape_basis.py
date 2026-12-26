"""将四个白孔的整体刚体运动和内部相对变化分离。形状仅从本折开发段估计。"""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from back_geometry import skew
from body import rigid3d
from field_calibration import distortion,centers,triangulate
from reconstruction import save
from tracks import FRAMES
from temporal import solve_observations
from matcher import GATE


def shape_basis(body):
    # 对称配准，内部形状与三个平移和三个微转动都正交。机体名义坐标原点仍在主翼孔中点。
    rigid=np.column_stack((-skew(body).reshape(-1,3),np.tile(np.eye(3),(4,1))))
    basis=null_space(rigid.T)
    if basis.shape!=(12,6):
        raise ArithmeticError('四孔模板不能建立独立形状坐标')
    return basis.reshape(4,3,6)


def train(out,folder,body,T,P,held):
    # 只接收开发段标定阶段已经确认的实测像点。姿态、轮廓、最终分配和留出点都不传入。
    with np.load(out/'camera_models.npz')as record:
        np.testing.assert_array_equal(held,record['held'])
        np.testing.assert_array_equal(body,record['body'])
        fi=np.searchsorted(FRAMES,record['training_frames'])
        ki=record['training_markers']
        np.testing.assert_array_equal(FRAMES[fi],record['training_frames'])
        if held[fi].any() or len(np.unique(fi*4+ki))!=len(fi):
            raise ArithmeticError('形状训练接收到跨段或重复的标记')
        y=np.full((len(FRAMES),4,4,2),np.nan)
        y[fi,ki]=record['training_inputs']
    active=(np.isfinite(y[...,0]).sum(2)>=2).all(1)
    if held[active].any() or active.sum()<6:
        raise ArithmeticError('缺少独立四孔测深开发帧')
    xyz,error=triangulate(y[active],T,P)
    A=np.stack([rigid3d(body,r)for r in xyz])
    internal=(xyz-A[:,None,:,3])@A[:,:,:3]-body
    basis=shape_basis(body)
    mat=basis.reshape(12,6)
    q=internal.reshape(-1,12)@mat
    np.testing.assert_allclose(q@mat.T,internal.reshape(-1,12),atol=1.e-11,rtol=0.)
    # 名义模板固定，使用关于零的二阶矩，包含交会误差。它不等于纯结构形变协方差。
    moment=q.T@q/len(q)
    dof=2*int(np.isfinite(error).sum())-12*len(xyz)
    if dof<=0 or np.linalg.matrix_rank(moment)!=6:
        raise ArithmeticError('训练观测不足以估计形状或像面波动')
    sigma=float(np.sqrt(np.nansum(error**2)/dof))
    if not np.isfinite(sigma) or sigma<=0.:
        raise ArithmeticError('像面噪声不可测')
    spread=basis@np.linalg.cholesky(moment)
    with (folder/'model.npz').open('xb')as fp:
        np.savez(fp,frames=FRAMES,held=held,training=active,training_frames=FRAMES[active],
                 observed=y[active],xyz=xyz,reference=body,basis=basis,coefficients_m=q,
                 moment_m2=moment,spread=spread,sigma_px=sigma,dof=dof)
    save(folder/'model.json',dict(frames=len(q),dof=dof,sigma_px=sigma,
         spread_mm=(np.sqrt(np.linalg.eigvalsh(moment))*1000.).tolist(),
         note='开发时段四孔分别拥有双机以上实测。整体刚体变换由四点等权配准定义。内部变化关于固定模板的二阶矩包括像点、相机与几何误差，不能等同物理变形。'))
    return body,T,P,spread,sigma


def linearize(A,points,T,P,c,k):
    local=points[k]@A[:,:3].T
    world=local+A[:,3]
    lens=(T[c,:,:3]@world[...,None])[...,0]+T[c,:,3]
    if (lens[:,2]<=0.).any():
        raise ArithmeticError('投影落在相机后方')
    uv,D,_=distortion(lens,P[c],True,lens_jac=False)
    G=D@T[c,:,:3]
    J=np.concatenate((-G@skew(local),G),axis=2)
    return uv,J,G@A[:,:3]


def active_basis(A,model,c,k):
    # 先消去刚体姿态。只给原图能分辨的白化形状方向设置自由度。
    body,T,P,spread,_=model
    _,J,B=linearize(A,body,T,P,c,k)
    H=J.reshape(-1,6)
    if np.linalg.matrix_rank(H)<6:
        return None
    S=(B@spread[k]).reshape(-1,6)
    Q,_=np.linalg.qr(H)
    orth=S-Q@(Q.T@S)
    # 每个白孔单机可辨至多二维，多机最多三维。病态或奇异几何按实际秩记录。
    cap=int(np.minimum(2*np.bincount(k,minlength=4),3).sum())-6
    count=int(np.linalg.matrix_rank(np.column_stack((H,S)))-6)
    if count<=0 or count>cap:
        return None
    _,sv,V=np.linalg.svd(orth,full_matrices=False)
    return spread@V[:count].T,sv[:count]


def left_jacobian(phi):
    theta=np.linalg.norm(phi)
    K=skew(phi)
    z=theta**2
    if theta<np.finfo(float).eps**.25:
        a=.5-z/24.+z*z/720.
        b=1./6.-z/120.+z*z/5040.
    else:
        a=(1.-np.cos(theta))/z
        b=(theta-np.sin(theta))/(z*theta)
    return np.eye(3)+a*K+b*(K@K)


class Measurement:
    def __init__(self,model,seed,obs,basis):
        self.body,self.T,self.P,_,self.sigma=model
        self.c,self.k=np.nonzero(np.isfinite(obs[...,0]))
        self.y=obs[self.c,self.k]
        self.seed=seed
        self.basis=basis

    def state(self,x):
        A=np.column_stack((Rotation.from_rotvec(x[:3]).as_matrix()@self.seed[:,:3],x[3:6]+self.seed[:,3]))
        return A,self.body+self.basis@x[6:]

    def evaluate(self,x,jac):
        A,body=self.state(x)
        uv,J,B=linearize(A,body,self.T,self.P,self.c,self.k)
        if not jac:
            return np.r_[(uv-self.y).ravel(),self.sigma*x[6:]]
        J[:,:,:3]=J[:,:,:3]@left_jacobian(x[:3])
        dim=self.basis.shape[-1]
        Z=np.concatenate((J,B@self.basis[self.k]),axis=2).reshape(-1,6+dim)
        prior=np.column_stack((np.zeros((dim,6)),self.sigma*np.eye(dim)))
        return np.vstack((Z,prior))

    def solve(self):
        d=self.basis.shape[-1]
        fit=least_squares(lambda x:self.evaluate(x,False),np.zeros(6+d),jac=lambda x:self.evaluate(x,True),
                          method='lm',ftol=1.e-10,xtol=1.e-10,gtol=1.e-10,max_nfev=70)
        if not fit.success:
            raise ArithmeticError('形状和姿态联合求解未收敛')
        if np.linalg.matrix_rank(fit.jac[:-d])<6+d:
            return None
        A,body=self.state(fit.x)
        # 线性条件敏感度只反映模型内不确定度，不包含相机参数误差和模型外系统偏差。
        covariance=np.linalg.inv(fit.jac.T@fit.jac)*self.sigma**2
        return A,body,fit.x[6:],covariance[:6,:6]


STATES=np.array(['无候选任务','视角或白孔不足','未能独立建立刚体初值','形状或位姿不可辨',
                 '上表面朝向不符','联合测量'])


def measure(task):
    index,model,obs,seed=task
    body,T,P,_,_=model
    c,k=np.nonzero(np.isfinite(obs[...,0]))
    if len(c)<4 or len(np.unique(k))<3:
        return index,1,None,None
    if seed is None:
        # 留机检查只有其他机位的本帧原始实测可进入初值与求解，不读取全机姿态。
        init=solve_observations(body,obs,T,P,np.full((3,4),np.nan),GATE)
        if init is None:
            return index,2,None,None
        seed=init[0]
    basis=active_basis(seed,model,c,k)
    if basis is None:
        return index,3,seed,None
    B,sv=basis
    solved=Measurement(model,seed,obs,B).solve()
    if solved is None:
        return index,3,seed,None
    A,X,z,cov=solved
    if np.any((centers(T)[np.unique(c)]-A[:,3])@A[:,2]>=0.):
        return index,4,seed,None
    return index,5,seed,(A,X,z,cov,sv)
