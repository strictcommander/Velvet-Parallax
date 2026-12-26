"""固定首对基线长度，联合估计相机相对位姿、径向畸变和各次实测点的三维坐标。"""
import numpy as np
from scipy.spatial.transform import Rotation
from dataclasses import replace
from field_calibration import centers, extrinsics, triangulate, distortion, world, stats, project
from reconstruction import save, table, now
from tracks import validation_frames, FRAMES


def skew(a):
    h=np.zeros((len(a),3,3))
    x,y,z=a.T
    h[:,0,1]=-z
    h[:,1,0]=z
    h[:,0,2]=y
    h[:,2,0]=-y
    h[:,1,2]=-x
    h[:,2,1]=x
    return h


def tangent(v):
    return np.linalg.svd(v[None],full_matrices=True)[2][1:].T


def sum_rows(a,i,n):
    out=np.zeros((n,*a.shape[1:]))
    np.add.at(out,i,a)
    return out


def lenses(calib):
    return np.column_stack((calib.K[:,0,0],calib.K[:,1,1],calib.K[:,:2,2],calib.d))


def to_survey(T,prior):
    # 最后只变换坐标系，保持所有相对距离不变。光心来自外部勘测，其偏差单独报告。
    a,b=centers(T),centers(prior)
    x,y=a-a.mean(0),b-b.mean(0)
    if min(np.linalg.matrix_rank(x),np.linalg.matrix_rank(y))<2:
        raise ArithmeticError('光心共线，无法定向')
    u,s,v=np.linalg.svd(x.T@y)
    q=u@np.diag([1,1,np.linalg.det(u@v)])@v
    return extrinsics(T[:,:,:3]@q, x@q+b.mean(0))


class Joint:
    """局部未知量按物点分组，不强迫飞机四点绝对刚性。场地和飞行观测均按原始像素计。"""
    def __init__(self, T, P, points, *, scale=1.):
        C=centers(T)
        self.scale=scale
        self.baseline=np.linalg.norm(C[1]-C[0])
        self.n=len(points)
        self.cameras=len(C)
        self.pose_count=6*(len(C)-1)-1
        self.width=self.pose_count+2*len(C)
        X,_=triangulate(points,T,P)
        self.i,self.c=np.nonzero(np.isfinite(points[...,0]))
        self.obs=points[self.i,self.c]
        if not np.isfinite(X).all() or self.baseline<=0 or 2*len(self.obs)<3*self.n+self.width:
            raise ValueError('已知同名点不能约束标定模型')
        self.initial=T[:,:,:3].copy(),C,P.copy(),X

    def evaluate(self,state,derivative):
        R,C,P,X=state
        c=self.c
        v=(R[c]@(X[self.i]-C[c])[...,None])[...,0]
        if np.any(v[:,2]<=0):
            raise ArithmeticError('存在相机后方观测')
        if not derivative:
            return distortion(v,P[c])-self.obs
        uv,D,L=distortion(v,P[c],True)
        local=D@R[c]
        G=np.zeros((len(c),2,self.width))
        # 第一台相机定义坐标规范。第二台光心只沿固定半径球面的两个切向自由度移动。
        for j in range(self.cameras):
            use=c==j
            k=self.pose_count+2*j
            G[use,:,k:k+2]=L[use,:,4:6]
            if j==0:
                continue
            a=3*(j-1)
            b=3*(self.cameras-1)
            G[use,:,a:a+3]=-D[use]@skew(v[use])
            if j==1:
                G[use,:,b:b+2]=-local[use]@tangent(C[1]-C[0])
            else:
                k=b+2+3*(j-2)
                G[use,:,k:k+3]=-local[use]
        return uv-self.obs,G,local

    def move(self,state,g,t):
        R,C,P,X=state
        b=3*(self.cameras-1)
        D=C.copy()
        U=R.copy()
        U[1:]=Rotation.from_rotvec(g[:b].reshape(-1,3)).as_matrix()@R[1:]
        edge=C[1]-C[0]
        v=edge+tangent(edge)@g[b:b+2]
        D[1]=D[0]+v*(self.baseline/np.linalg.norm(v))
        D[2:]+=g[b+2:self.pose_count].reshape(-1,3)
        Q=P.copy()
        Q[:,4:6]+=g[self.pose_count:].reshape(-1,2)
        return U,D,Q,X+t

    def verify(self):
        rng=np.random.default_rng(21)
        g=rng.normal(size=self.width)
        x=rng.normal(size=(self.n,3))
        eps=1.e-6
        a,b=(self.evaluate(self.move(self.initial,g*h,x*h),False) for h in (-eps,eps))
        _,G,L=self.evaluate(self.initial,True)
        err=np.max(np.abs((b-a)/(2*eps)-G@g-(L@x[self.i,:,None])[...,0]))
        if not np.isfinite(err) or err>5.e-5:
            raise ArithmeticError(('标定投影导数不一致',err))
        return float(err)

    def loss(self,e):
        # 二维残差按向量长度进入平滑 L1，转折尺度取要求的 1 像素。没有丢点。
        length=np.sqrt(1.+np.sum(e*e,axis=1)/self.scale**2)
        return self.scale**2*np.sum(length-1.), 1./length

    def solve(self,trace):
        state=self.initial
        damping=.001
        for step in range(100):
            e,G,L=self.evaluate(state,True)
            cost,w=self.loss(e)
            Ji=L.transpose(0,2,1)*w[:,None,None]
            A=sum_rows(Ji@L,self.i,self.n)
            U=sum_rows(Ji@G,self.i,self.n)
            b=sum_rows((Ji@e[...,None])[...,0],self.i,self.n)
            H=G.reshape(-1,self.width).T@(G*w[:,None,None]).reshape(-1,self.width)
            g=G.reshape(-1,self.width).T@(e*w[:,None]).ravel()
            if np.linalg.matrix_rank(A).min()!=3:
                raise ArithmeticError('物点交会退化')
            B=U.reshape(-1,self.width).T
            S=H-B@np.linalg.solve(A,U).reshape(-1,self.width)
            d=np.sqrt(np.diag(S))
            if np.any(d<=0) or np.linalg.matrix_rank(S/d[:,None]/d)!=self.width:
                raise ArithmeticError('相机和畸变参数缺少独立约束')
            scale=np.sqrt(np.diagonal(A,axis1=1,axis2=2))
            gradient=max(np.max(np.abs(b)/scale),np.max(np.abs(g)/np.sqrt(np.diag(H))))
            if gradient<1.e-6:
                return state, float(gradient), float(np.linalg.cond(S/d[:,None]/d))
            for trial in range(24):
                D=A.copy()
                k=np.arange(3)
                D[:,k,k]*=1.+damping
                V=np.linalg.solve(D,np.concatenate([U,b[...,None]],axis=-1))
                F=B@V.reshape(-1,self.width+1)
                reduced=H+damping*np.diag(np.diag(H))-F[:,:-1]
                dc=np.linalg.solve(reduced,F[:,-1]-g)
                dx=-V@np.r_[dc,1.]
                candidate=self.move(state,dc,dx)
                new,_=self.loss(self.evaluate(candidate,False))
                if not np.isfinite(new):
                    raise ArithmeticError('联合标定出现非有限目标函数')
                trace.append((step,trial,cost,new,damping,gradient,int(new<cost)))
                if new<cost:
                    state=candidate
                    damping/=3.
                    break
                damping*=10.
            else:
                raise ArithmeticError(('联合标定未找到下降方向',gradient))
        raise ArithmeticError('联合标定达到迭代上限')


def joint_calibration(out,calib,development):
    t=now()
    mask=~validation_frames()
    if np.any(np.isfinite(development[~mask])):
        raise ValueError('开发点含留出帧')
    visible=np.isfinite(development[...,0]).sum(1)>=2
    f,m=np.nonzero(visible)
    dynamic=development[f,:,m,:]
    with np.load(out/'field'/'cameras.npz') as site:
        landmarks,repeat,names=site['obs_A'],site['obs_B'],site['anchors'].tolist()
    observations=np.concatenate([landmarks,dynamic])
    fixed=len(landmarks)
    J=Joint(calib.T,lenses(calib),observations)
    derivative=J.verify()
    trace=[]
    (R,C,P,X),gradient,condition=J.solve(trace)
    T=to_survey(extrinsics(R,C),calib.T)
    corrected=replace(calib,T=T,d=P[:,4:].copy())
    X0,e0=triangulate(observations,calib.T,lenses(calib))
    X1,e1=triangulate(observations,T,P)
    if not np.array_equal(np.isfinite(e0),np.isfinite(e1)):
        raise ArithmeticError('校准前后交会数量不一致')
    survey=centers(calib.T)
    fitted=centers(T)
    tb,transform=world(X1[:fixed],names,T)
    xyz_base=(X1[:fixed]-transform[:3,3])@transform[:3,:3]
    u=project(X1[:fixed],T,P)[0]
    np.testing.assert_allclose(project(xyz_base,tb,P)[0],u,rtol=0.,atol=1.e-8)
    dz=np.linalg.norm(fitted[1]-fitted[0])
    if abs(dz-J.baseline)>1.e-9:
        raise ArithmeticError('参照基线发生变化')
    def report(a):
        return stats(a[np.isfinite(a)])
    details=dict(started=t,finished=now(),static_landmarks=fixed,develop_points=len(f),develop_frames=len(np.unique(f)),
                 model='固定焦距与主点，固定首对基线长度，联合标定各相机相对位姿和双径向系数',
                 train_obs=int(np.isfinite(dynamic[...,0]).sum()),held_in_fit=0,scale_px=J.scale,
                 static_before=report(e0[:fixed]),static_after=report(e1[:fixed]),
                 repeated_scene_after=report(np.linalg.norm(u-repeat,axis=-1)),
                 dynamic_before=report(e0[fixed:]),dynamic_after=report(e1[fixed:]),
                 condition=condition,gradient=gradient,derivative_error=derivative,
                 scale_baseline_m=J.baseline,survey_center_shift_mm=(1000*np.linalg.norm(fitted-survey,axis=1)).tolist(),
                 coordinate_system='首对勘测基线定尺，以全部光心刚体配准回外部勘测系。另存四孔基座坐标变换，非绝对精度证明。')
    save(out/'joint.json',details)
    table(out/'联合标定迭代.csv',['迭代','试探','初始代价','新代价','阻尼','归一化梯度','接受'],trace)
    with (out/'camera_models.npz').open('xb') as fp:
        np.savez(fp,T_static=calib.T,K_static=calib.K,distortion_static=calib.d,
                 T=T,K=corrected.K,distortion=corrected.d,T_base=tb,external_from_base=transform,
                 cameras=calib.cameras,training_frames=FRAMES[f],training_markers=m,training_inputs=dynamic,
                 held=validation_frames(),landmarks=landmarks,repeat=repeat,ground_external=X1[:fixed],
                 ground_base=xyz_base,anchors=np.array(names))
    print('联合标定',details,flush=True)
    return corrected
