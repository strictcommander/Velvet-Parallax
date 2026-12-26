"""开发时段相机、固定场地、动态标记与可变形四点几何联合估计。"""
import numpy as np
from body import to_body,rigid3d
from camera_geometry import Optic,skew,sum_rows


def basis():
    # 主翼两标记中点为原点，横轴沿两点连线。尾翼中点和主翼中点定义纵向轴。
    M=np.zeros((4,3,6))
    M[0,1,0]=-1.
    M[1,1,0]=1.
    M[2,:,1:4]=np.eye(3)
    M[3,0,4]=M[3,1,5]=1.
    M[3,2,3]=-1.
    return M


def rotate(q):
    angle=np.sqrt((q*q).sum(1))[:,None,None]
    W=skew(q).astype(np.longdouble)
    return np.eye(3,dtype=np.longdouble)+np.sinc(angle/np.pi)*W+.5*np.sinc(.5*angle/np.pi)**2*(W@W)


class Elastic:
    def __init__(self,T,P,site,obs,frames,keys,turned):
        # 同一时刻至少三个标记具有独立三维位置才形成刚体，其他标记保留独立点约束。
        _,inv,num=np.unique(frames,return_inverse=True,return_counts=True)
        grouped=num[inv]>=3
        self.na=len(site)+int((~grouped).sum())
        self.f,self.id=np.unique(frames[grouped],return_inverse=True)
        self.nb=len(self.f)
        self.k=keys[grouped]
        self.M=basis()
        allobs=np.concatenate((site,obs[~grouped],obs[grouped]))
        self.base=Optic(T,P,allobs,turned)
        self.order=np.r_[np.flatnonzero(~grouped),np.flatnonzero(grouped)]
        self.grouped=grouped
        r,c,p,x=self.base.initial
        self.size=self.base.width+6
        xyz=np.full((self.nb,4,3),np.nan)
        xyz[self.id,self.k]=x[self.na:]
        valid=np.isfinite(xyz[...,0])
        full=valid.all(1)
        if full.sum()<10 or (valid.sum(1)<3).any():
            raise ValueError('开发帧的三维支撑不足')
        body=np.median(to_body(xyz[full]),axis=0)
        param=np.linalg.lstsq(self.M.reshape(12,6),body.ravel(),rcond=None)[0]
        np.testing.assert_allclose(self.M@param,body,atol=1.e-10)
        poses=np.stack([rigid3d(body[s],row[s])for s,row in zip(valid,xyz)])
        self.initial=r,c,p,x,poses[:,:,:3],poses[:,:,3],param
        # 开发段无结构先验的像点方差与边长方差。用中位数绝对偏差比较，公因子相消。
        residual=self.base.evaluate(self.base.initial,False)
        notsite=self.base.i>=len(site)
        e=residual[notsite].ravel()
        dof=len(e)-3*len(obs)
        if dof<=0:
            raise ValueError("每个动态位置至少需要两台相机")
        sigma=np.median(abs(e-np.median(e)))*np.sqrt(len(e)/dof)
        lengths=np.stack([np.linalg.norm(xyz[:,j]-xyz[:,k],axis=-1)for j in range(4)for k in range(j+1,4)],axis=1)
        free=lengths-np.nanmedian(lengths,axis=0)
        sigma3=np.nanmedian(abs(free))/np.sqrt(2.)
        if not (np.isfinite([sigma,sigma3]).all() and sigma>0 and sigma3>0):
            raise ArithmeticError('噪声尺度退化')
        self.ratio=float(sigma/sigma3)
        self.meta=dict(pixel_mad=float(sigma),point_mad_mm=float(sigma3*1000),ratio=self.ratio)


    def extra(self,state,derivative):
        r,c,p,x,Q,y,z=state
        local=(self.M@z)[self.k]
        rotated=(Q[self.id]@local[...,None])[...,0]
        v=x[self.na:]-rotated-y[self.id]
        if not derivative:return v
        r=np.asarray(rotated,float)
        J=np.concatenate((np.asarray(Q,float)[self.id]@self.M[self.k],-skew(r),np.broadcast_to(np.eye(3),(len(r),3,3))),axis=2)
        return np.asarray(v,float),J

    def move(self,state,dc,dx,dq):
        cam=self.base.move(state[:4],dc[:-6],dx)
        Q,y,z=(np.asarray(v,np.longdouble)for v in state[4:])
        r=rotate(np.asarray(dq[:,:3],np.longdouble))
        return (*cam,r@Q,y+dq[:,3:],z+dc[-6:])

    def verify(self):
        pixel=self.base.verify()
        rng=np.random.default_rng(37)
        dc=rng.normal(size=self.size)
        dx=rng.normal(size=(self.base.n,3))
        dq=rng.normal(size=(self.nb,6))
        eps=1.e-6
        a,b=(self.extra(self.move(self.initial,dc*h,dx*h,dq*h),False)for h in (-eps,eps))
        _,J=self.extra(self.initial,True)
        j=dx[self.na:]-J[:,:,:6]@dc[-6:]-(J[:,:,6:]@dq[self.id,:,None])[...,0]
        err=float(np.max(np.abs((b-a)/(2*eps)-j)))
        if not np.isfinite(err) or err>5.e-6:
            raise ArithmeticError(('弹性约束投影导数不一致',err))
        return max(err,pixel)

    def solve(self,trace):
        state=self.initial
        damping=.001
        w3=self.ratio**2
        ix=np.arange(3)
        iq=np.arange(6)
        gsize=self.size
        n=self.base.n
        m=self.base.width
        grouped=slice(self.na,None)
        for step in range(100):
            e,G,L=self.base.evaluate(state[:4],True)
            cost,w=self.base.loss(e)
            err,J=self.extra(state,True)
            cost+=.5*w3*np.sum(self.extra(state,False)**2)
            W=w[:,None,None]*np.eye(2)-w[:,None,None]**3*e[:,:,None]*e[:,None,:]
            grad=e*w[:,None]
            H=np.zeros((gsize,gsize+1))
            H[:m,:m]=G.reshape(-1,m).T@(W@G).reshape(-1,m)
            H[:m,-1]=G.reshape(-1,m).T@grad.ravel()
            Lt=L.transpose(0,2,1)
            A=sum_rows(Lt@W@L,self.base.i,n)
            B=np.zeros((n,3,gsize+7))
            B[:,:,:m]=sum_rows(Lt@W@G,self.base.i,n)
            B[:,:,-1]=sum_rows((Lt@grad[...,None])[...,0],self.base.i,n)
            # 动态标记的每个三维位置保留为独立变量，按刚体偏差与实测噪声比给出几何约束。
            A[grouped]+=w3*np.eye(3)
            B[grouped,:,m:-1]-=w3*J
            B[grouped,:,-1]+=w3*err
            Jt=J.transpose(0,2,1)
            full=w3*(Jt@np.concatenate((J,-err[...,None]),axis=-1))
            H[m:,m:-1]+=full[:,:6,:6].sum(0)
            H[m:,-1]+=full[:,:6,-1].sum(0)
            Q=np.zeros((self.nb,6,gsize+7))
            Q[:,:,m:]=sum_rows(full[:,6:,:],self.id,self.nb)
            if np.linalg.matrix_rank(A).min()!=3 or np.linalg.matrix_rank(Q[:,:,gsize:-1]).min()!=6:
                raise ArithmeticError('弹性约束或独立点退化')
            scale=np.sqrt(np.diagonal(A,axis1=1,axis2=2))
            gradient=max(np.max(abs(B[:,:,-1])/scale),
                         np.max(abs(H[:,-1])/np.sqrt(np.diag(H))),
                         np.max(abs(Q[:,:,-1])/np.sqrt(Q[:,iq,gsize+iq])))

            def reduce_system(lam):
                # 先消元逐点三维位置，再消元逐时刻机身位姿，只保留公共相机和六个模板几何量。
                D=A.copy()
                D[:,ix,ix]*=1.+lam
                V=np.linalg.solve(D,B)
                W0=B[:,:,:gsize].reshape(-1,gsize)
                E=H.copy()
                E[np.arange(gsize),np.arange(gsize)]*=1.+lam
                E[:,:-1]-=W0.T@V[:,:,:gsize].reshape(-1,gsize)
                E[:,-1]-=W0.T@V[:,:,-1].ravel()
                R=Q.copy()
                R[:,iq,gsize+iq]*=1.+lam
                R-=sum_rows(B[grouped,:,gsize:-1].transpose(0,2,1)@V[grouped],self.id,self.nb)
                Y=np.linalg.solve(R[:,:,gsize:-1],np.concatenate((R[:,:,:gsize],R[:,:,-1:]),axis=2))
                S=E-R[:,:,:gsize].reshape(-1,gsize).T@Y.reshape(-1,gsize+1)
                return S,Y,V

            S,_,_=reduce_system(0.)
            d=np.sqrt(np.diag(S))
            if np.any(d<=0) or np.linalg.matrix_rank(S[:,:-1]/d[:,None]/d)!=gsize:
                raise ArithmeticError('相机与弹性模板参数缺少独立约束')
            if gradient<1.e-6:
                return state,float(gradient),float(np.linalg.cond(S[:,:-1]/d[:,None]/d))
            for trial in range(24):
                M,Y,V=reduce_system(damping)
                dc=np.linalg.solve(M[:,:-1],-M[:,-1])
                dq=-Y@np.r_[dc,1.]
                dx=-V[:,:,:gsize]@dc-V[:,:,-1]
                dx[grouped]-=(V[grouped,:,gsize:-1]@dq[self.id,:,None])[...,0]
                candidate=self.move(state,dc,dx,dq)
                r,c,p,x=candidate[:4]
                z=np.sum(r[self.base.c,2,:]*(x[self.base.i]-c[self.base.c]),axis=1)
                if not np.all(z>0) or np.any(p[:,:2]<=0) or candidate[-1][0]<=0 or candidate[-1][1]+candidate[-1][4]>=0:
                    damping*=10.
                    continue
                new,_=self.base.loss(self.base.evaluate(candidate[:4],False))
                new+=.5*w3*np.sum(self.extra(candidate,False)**2)
                if not np.isfinite(new):
                    raise ArithmeticError('联合估计出现非有限目标函数')
                trace.append((step,trial,cost,new,damping,gradient,int(new<cost)))
                if new<cost:
                    state=candidate
                    damping/=3.
                    break
                damping*=10.
            else:
                raise ArithmeticError(('联合标定未找到下降方向',gradient,cost))
        raise ArithmeticError(('联合标定达到迭代上限',gradient,cost))
