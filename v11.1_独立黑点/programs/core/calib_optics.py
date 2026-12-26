"""多机像素投影、三角测量和独立点的相机联合优化。T 世界到相机，P 为 OpenCV 九参数。"""
import numpy as np
from point_rank import point_rank
from scipy.spatial.transform import Rotation
from calib_scene import points,centers

def camera_frame(T,P):
    if T.ndim!=3 or len(T)<2 or T.shape[1:]!=(3,4) or P.shape!=(len(T),9) or not np.isfinite(T).all() or not np.isfinite(P).all():
        raise ValueError('相机模型维数或数值无效')
    if np.any(P[:,:2]<=0):raise ValueError('焦距必须为正')
    R=T[:,:,:3]
    np.testing.assert_allclose(R@R.transpose(0,2,1),np.tile(np.eye(3),(len(T),1,1)),atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(R),np.ones(len(T)),atol=1e-8)

def distortion(V,p,jac=False):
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

def cross_product(V):
    x,y,z=V.T
    o=np.zeros(len(x))
    return np.stack((o,-z,y,z,o,-x,-y,x,o),axis=1).reshape(-1,3,3)

def tangent(d):
    return np.linalg.svd(d[None],full_matrices=True)[2][1:].T

def extrinsics(R,C):
    return np.concatenate((R,-R@C[...,None]),axis=2)

def sum_groups(v,groups,n):
    ans=np.zeros((n,*v.shape[1:]))
    np.add.at(ans,groups,v)
    return ans

class Bundle:
    """固定光心，或固定参考相机与首对基线。三维点逐个优化，不用机体初值和时序平滑。"""
    def __init__(self,T,P,obs,lens=(),fixed_centers=False):
        camera_frame(T,P)
        if len(set(lens))!=len(lens) or any(j not in range(4,9) for j in lens):raise ValueError('只允许优化畸变项')
        self.lens=tuple(lens)
        self.cameras=len(T)
        self.fixed_centers=fixed_centers
        self.rot=3*self.cameras if fixed_centers else 3*(self.cameras-1)
        self.pose=self.rot if fixed_centers else 6*self.cameras-7
        self.d=self.pose+self.cameras*len(self.lens)
        if obs.shape[-2:]!=(len(T),2):raise ValueError('观测末尾维度与机位不符')
        x=np.asarray(obs,dtype=float).reshape(-1,self.cameras,2)
        eligible=np.isfinite(x[...,0]).sum(axis=1)>=2
        selection=x[eligible]
        self.index=np.flatnonzero(eligible)
        self.i,self.c=np.nonzero(np.isfinite(selection[...,0]))
        self.y=selection[self.i,self.c]
        self.n=len(selection)
        if len(self.y)*2<self.d+self.n*3:raise ValueError('多机独立约束不足')
        X,_=triangulate(selection,T,P)
        C=centers(T)
        if fixed_centers and point_rank(C)<2:raise ValueError('固定光心模式至少需三个不共线光心')
        self.length=np.linalg.norm(C[1]-C[0])
        if self.length<=0:raise ValueError('参考基线长度必须为正')
        self.initial=T[:,:,:3].copy(),C,P.copy(),X

    def residual(self,state,jac=False):
        R,C,P,X=state
        i,c=self.i,self.c
        V=(R[c]@(X[i]-C[c])[...,None])[...,0]
        if np.any(V[:,2]<=0):raise ArithmeticError('优化后出现负深度')
        if not jac:return distortion(V,P[c])-self.y
        y,Q,D=distortion(V,P[c],True)
        Y=Q@R[c]
        G=np.zeros((len(c),2,self.d))
        for j in range(self.cameras):
            a=c==j
            if self.fixed_centers:
                G[a,:,3*j:3*j+3]=-Q[a]@cross_product(V[a])
            elif j:
                G[a,:,3*j-3:3*j]=-Q[a]@cross_product(V[a])
                if j==1:G[a,:,self.rot:self.rot+2]=-Y[a]@tangent(C[1]-C[0])
                else:G[a,:,self.rot+2+3*(j-2):self.rot+5+3*(j-2)]=-Y[a]
            if self.lens:
                span=len(self.lens)
                G[a,:,self.pose+j*span:self.pose+(j+1)*span]=D[a][:,:,self.lens]
        return y-self.y,G,Y

    def advance(self,state,g,u):
        R,C,P,X=state
        R=R.copy();C=C.copy();P=P.copy()
        start=0 if self.fixed_centers else 1
        R[start:]=Rotation.from_rotvec(g[:self.rot].reshape(-1,3)).as_matrix()@R[start:]
        if not self.fixed_centers:
            base=C[1]-C[0]
            shifted=base+tangent(base)@g[self.rot:self.rot+2]
            C[1]=C[0]+shifted*(self.length/np.linalg.norm(shifted))
            C[2:]+=g[self.rot+2:self.pose].reshape(-1,3)
        if self.lens:P[:,self.lens]+=g[self.pose:].reshape(self.cameras,-1)
        return R,C,P,X+u

    def verify(self):
        rand=np.random.default_rng(18)
        g=rand.normal(size=self.d);u=rand.normal(size=(self.n,3))
        eps=1.e-6
        y=[self.residual(self.advance(self.initial,s*eps*g,s*eps*u)) for s in (-1,1)]
        _,G,Y=self.residual(self.initial,True)
        prediction=G@g+(Y@u[self.i,:,None])[...,0]
        diff=np.max(np.abs(prediction-(y[1]-y[0])/(2*eps)))
        if diff>5.e-5:raise ArithmeticError('相机解析导数与差分不符')
        return float(diff)

    def fit(self,history):
        state=self.initial
        lam=1.e-3
        # 阻尼高斯牛顿，消去各个独立三维点的局部增量。
        for outer in range(100):
            e,G,Y=self.residual(state,True)
            A=G.reshape(-1,self.d)
            H=A.T@A
            v=A.T@e.ravel()
            W=sum_groups(Y.transpose(0,2,1)@G,self.i,self.n)
            L=sum_groups(Y.transpose(0,2,1)@Y,self.i,self.n)
            b=sum_groups(Y.transpose(0,2,1)@e[...,None],self.i,self.n)
            if np.any(np.linalg.matrix_rank(L)<3):raise ArithmeticError('三角点几何秩不足')
            cost=(e*e).sum()
            # 消去局部点，按未加阻尼的一阶模型能降低的最大平方和判定收敛。
            # 不用“大阻尼下步长趋零”作结束条件，避免未确定或未收敛的参数混入结果。
            S0=np.linalg.solve(L,np.concatenate((W,b),axis=2))
            F0=W.reshape(-1,self.d).T@S0.reshape(-1,self.d+1)
            schur=H-F0[:,:-1]
            if np.linalg.matrix_rank(schur)!=self.d:raise ArithmeticError('相机约束不足')
            q=v-F0[:,-1]
            decrease=q@np.linalg.solve(schur,q)+(b*S0[:,:,-1:]).sum()
            if decrease<0 or not np.isfinite(decrease):raise ArithmeticError('无阻尼相机正规方程数值不稳定')
            if decrease<=1.e-10*cost+np.finfo(float).eps**2*(self.y*self.y).sum():
                R,C,P,X=state
                return extrinsics(R,C),P,X
            diag=np.arange(3)
            for inner in range(24):
                M=L.copy();M[:,diag,diag]*=1+lam
                S=np.linalg.solve(M,np.concatenate((W,b),axis=2))
                F=W.reshape(-1,self.d).T@S.reshape(-1,self.d+1)
                hg=H+lam*np.diag(np.diag(H))-F[:,:-1]
                g=np.linalg.solve(hg,F[:,-1]-v)
                u=-S@np.r_[g,1.]
                trial=self.advance(state,g,u)
                new=(self.residual(trial)**2).sum()
                if not np.isfinite(new):raise ArithmeticError('相机求解中出现非有限数值')
                history.append([outer,inner,float(lam),float(cost),float(new),bool(new<cost)])
                if new<cost:
                    state=trial
                    lam/=3
                    break
                lam*=10
            else:raise ArithmeticError('相机优化未找到下降方向')
        raise ArithmeticError('相机优化达到上限')
