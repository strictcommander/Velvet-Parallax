"""固定未转向相机光心，以开发时段白孔和现场观测联合约束转向相机和镜头。"""
import json
import numpy as np
from dataclasses import replace
from itertools import combinations
from field_calibration import (centers,extrinsics,triangulate,distortion,world,stats,project,
                               initialise,orient,points)
from reconstruction import save,table,now
from tracks import validation_frames,FRAMES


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


def sum_rows(a,i,n):
    out=np.zeros((n,*a.shape[1:]))
    np.add.at(out,i,a)
    return out


def lenses(calib):
    return np.column_stack((calib.K[:,0,0],calib.K[:,1,1],calib.K[:,:2,2],calib.d))


class CameraModel:
    """外部勘测提供尺度和世界系，固定至少三个不共线的光心，局部三维点独立消元。"""
    def __init__(self,T,P,obs,turned):
        C=centers(T)
        self.n=len(obs)
        self.i,self.c=np.nonzero(np.isfinite(obs[...,0]))
        self.obs=obs[self.i,self.c]
        self.translation=tuple(turned)
        anchors=np.asarray([p for j,p in enumerate(C) if j not in self.translation])
        if len(anchors)<3 or np.linalg.matrix_rank(anchors-anchors.mean(0))<2:
            raise ArithmeticError('要求至少三个不共线的固定光心')
        self.nlens=3*(len(C)+len(self.translation))
        self.width=self.nlens+5*len(C)
        X,_=triangulate(obs,T,P)
        if not np.isfinite(X).all() or 2*len(self.obs)<3*self.n+self.width:
            raise ValueError('点集不足以同时估计相机和镜头')
        self.initial=T[:,:,:3].copy(),C,P.copy(),X

    def evaluate(self,state,derivative):
        # 残差和状态用扩展精度累计，消元用双精度；以毫米尺度约束相机时避免末步舍入影响下降判据。
        R,C,P,X=(np.asarray(row,np.longdouble) for row in state)
        c=self.c
        v=(R[c]@(X[self.i]-C[c])[...,None])[...,0]
        if np.any(v[:,2]<=0):
            raise ArithmeticError('相机后方观测')
        e=np.asarray(distortion(v,P[c])-self.obs,np.float64)
        if not derivative:
            return e
        R,C,P,X=(np.asarray(row,np.float64) for row in state)
        v=np.asarray(v,np.float64)
        _,D,H=distortion(v,P[c],True)
        local=D@R[c]
        G=np.zeros((len(c),2,self.width))
        # 每台相机按方形像素约束只求一个焦距。两个主点坐标、两个径向畸变系数也各自独立。
        H[:,:,0]+=H[:,:,1]
        for j in range(len(C)):
            use=c==j
            k=self.nlens+5*j
            G[use,:,k:k+5]=H[use][:,:,[0,2,3,4,5]]
            G[use,:,3*j:3*j+3]=-D[use]@skew(v[use])
            if j in self.translation:
                b=3*(len(C)+self.translation.index(j))
                G[use,:,b:b+3]=-local[use]
        return e,G,local

    def move(self,state,g,t):
        R,C,P,X=(np.asarray(row,np.longdouble) for row in state)
        rot=g[:3*len(C)].reshape(-1,3).astype(np.longdouble)
        angle=np.sqrt((rot*rot).sum(1))[:,None,None]
        W=skew(rot).astype(np.longdouble)
        H=np.eye(3,dtype=np.longdouble)+np.sinc(angle/np.pi)*W+.5*np.sinc(.5*angle/np.pi)**2*(W@W)
        V=C.copy()
        if self.translation:
            V[list(self.translation)]+=g[3*len(C):self.nlens].reshape(-1,3)
        Q=P.copy()
        Q[:,[0,2,3,4,5]]+=g[self.nlens:].reshape(-1,5)
        Q[:,1]=Q[:,0]
        return H@R,V,Q,X+t

    def loss(self,e):
        # 二维光滑绝对值损失。全部测量进入目标函数。
        length=np.sqrt(1.+np.sum(np.asarray(e,np.longdouble)**2,axis=1))
        return np.sum(length-1.),np.asarray(1./length,np.float64)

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

    def solve(self,trace):
        # 光滑L1正定像素曲率矩阵，按局部三维点做精确消元。保持标定变量、目标与梯度停止条件。
        state=self.initial
        damping=.001
        for step in range(100):
            e,G,L=self.evaluate(state,True)
            cost,w=self.loss(e)
            W=w[:,None,None]*np.eye(2)-w[:,None,None]**3*e[:,:,None]*e[:,None,:]
            Ji=L.transpose(0,2,1)
            grad=e*w[:,None]
            A=sum_rows(Ji@W@L,self.i,self.n)
            U=sum_rows(Ji@W@G,self.i,self.n)
            b=sum_rows((Ji@grad[...,None])[...,0],self.i,self.n)
            H=G.reshape(-1,self.width).T@(W@G).reshape(-1,self.width)
            g=G.reshape(-1,self.width).T@grad.ravel()
            if np.linalg.matrix_rank(A).min()!=3:
                raise ArithmeticError('物点交会退化')
            B=U.reshape(-1,self.width).T
            S=H-B@np.linalg.solve(A,U).reshape(-1,self.width)
            d=np.sqrt(np.diag(S))
            if np.any(d<=0) or np.linalg.matrix_rank(S/d[:,None]/d)!=self.width:
                raise ArithmeticError('相机参数缺少独立约束')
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
                # 正深度是优化的定义域。越出定义域的试探步不可接受，收缩信赖域，保留所有观测。
                r,c,p,x=candidate
                z=np.sum(r[self.c,2,:]*(x[self.i]-c[self.c]),axis=1)
                if not np.all(z>0) or np.any(p[:,:2]<=0):
                    damping*=10.
                    continue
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
                raise ArithmeticError(('联合标定未找到下降方向',gradient,cost))
        raise ArithmeticError(('联合标定达到迭代上限',gradient,cost))

def score(errors):
    values=errors[np.isfinite(errors)]
    out=stats(values)
    if len(values):
        out['mean']=float(values.mean())
    return out


def solve_camera(T,P,obs,turned):
    model=CameraModel(T,P,obs,turned)
    derivative=model.verify()
    trace=[]
    (R,C,Q,_),gradient,condition=model.solve(trace)
    Q=np.asarray(Q,float)
    fit=extrinsics(np.asarray(R,float),np.asarray(C,float))
    # 检查整个像面径向变换的单调性。二次导数因子在闭区间的极值由端点和顶点给出。
    corners=np.array([[0,0],[4095,0],[0,2999],[4095,2999]])
    for p in Q:
        if np.any(p[:2]<=0) or np.any(p[6:]!=0):
            raise ArithmeticError('不支持的焦距或高阶畸变')
        r2=float(np.sum(points(corners,p)**2,axis=-1).max())
        u,v=p[4:6]
        tests=[0.,r2]
        if v>0:
            tests.append(np.clip(-3*u/(10*v),0,r2))
        if min(1+3*u*z+5*v*z*z for z in tests)<=0:
            raise ArithmeticError('镜头在有效画面上不可逆')
    details=dict(gradient=gradient,condition=condition,derivative_error=derivative,iterations=len(trace))
    return fit,Q,trace,details


def site_check(out,T0,P,landmarks,repeat,names,turned,dynamic):
    # 固定原图动态同名点，每折移除一组完整场地地标，再从原始勘测重求转角和联合标定。
    labels=np.array([[k for k,z in enumerate(names) if z[0]==tag[0]].index(j)%4 for j,tag in enumerate(names)])
    turnmask=np.isin(np.arange(len(T0)),turned)
    errors=np.full(repeat.shape[:2],np.nan)
    loo=np.full_like(errors,np.nan)
    for j in range(4):
        held=labels==j
        train=landmarks[~held]
        initial=orient(initialise(T0,P,train,turnmask),P,train)
        t,p,_,_=solve_camera(initial,P,np.concatenate((train,dynamic)),turned)
        _,errors[held]=triangulate(repeat[held],t,p)
        for c in range(len(t)):
            good=held & np.isfinite(repeat[:,c,0]) & (np.isfinite(repeat[:,:,0]).sum(1)>=3)
            if not good.any():
                continue
            xy=repeat[good].copy()
            xy[:,c]=np.nan
            xyz,_=triangulate(xy,t,p)
            uv,_=project(xyz,t,p)
            loo[good,c]=np.linalg.norm(uv[:,c]-repeat[good,c],axis=-1)
    if not np.array_equal(np.isfinite(errors),np.isfinite(repeat[...,0])):
        raise ArithmeticError('场地交叉检验数量不一致')
    with (out/'field_cross.npz').open('xb') as fp:
        np.savez(fp,labels=labels,reprojection=errors,hold_camera=loo,names=np.array(names))
    return dict(landmark=score(errors),camera=score(loo),
                note='整点四折移出场地地标，用第二组原图复核。动态身份由完整现场初标形成，故属于固定动态对应关系下的条件检验。')


def joint_calibration(out,calib,development):
    start=now()
    mask=~validation_frames()
    if np.any(np.isfinite(development[~mask])):
        raise ValueError('开发点含留出帧')
    f,m=np.nonzero(np.isfinite(development[...,0]).sum(1)>=2)
    dynamic=development[f,:,m,:]
    with np.load(out/'field'/'cameras.npz') as site:
        landmarks,repeat,names=site['obs_A'],site['obs_B'],site['anchors'].tolist()
        T0=site['T_initial']
    settings=json.loads((out/'field'/'configuration.json').read_text())['landmarks']
    turned=tuple(i for i,c in enumerate(calib.cameras) if c in settings['reoriented'])
    fixed=tuple(i for i in range(len(calib.cameras)) if i not in turned)
    observations=np.concatenate([landmarks,dynamic])
    nsite=len(landmarks)
    lens=lenses(calib)
    T,P,trace,quality=solve_camera(calib.T,lens,observations,turned)
    K=calib.K.copy()
    K[:,0,0],K[:,1,1],K[:,:2,2]=P[:,0],P[:,1],P[:,2:4]
    corrected=replace(calib,T=T,K=K,d=P[:,4:].copy())
    _,e0=triangulate(observations,calib.T,lens)
    X1,e1=triangulate(observations,T,P)
    if not np.array_equal(np.isfinite(e0),np.isfinite(e1)):
        raise ArithmeticError('校准前后交会数量不一致')
    survey=centers(calib.T)
    fitted=centers(T)
    np.testing.assert_allclose(fitted[list(fixed)],survey[list(fixed)],rtol=0.,atol=1.e-9)
    tb,transform=world(X1[:nsite],names,T)
    xyz_base=(X1[:nsite]-transform[:3,3])@transform[:3,:3]
    u=project(X1[:nsite],T,P)[0]
    np.testing.assert_allclose(project(xyz_base,tb,P)[0],u,rtol=0.,atol=1.e-8)
    baselines=[dict(pair=[a,b],length_m=float(np.linalg.norm(survey[a]-survey[b])))for a,b in combinations(fixed,2)]
    cross=site_check(out,T0,lens,landmarks,repeat,names,turned,dynamic)
    details=dict(started=start,finished=now(),static_landmarks=nsite,develop_points=len(f),develop_frames=len(np.unique(f)),
                 model='未转向相机光心固定，转向机光心可调，各机独立估计转角、等焦距、主点和双径向系数',
                 train_obs=int(np.isfinite(dynamic[...,0]).sum()),held_in_fit=0,scale_px=1.,
                 static_before=score(e0[:nsite]),static_after=score(e1[:nsite]),
                 repeated_scene_after=score(np.linalg.norm(u-repeat,axis=-1)),conditional_field_cv=cross,
                 dynamic_before=score(e0[nsite:]),dynamic_after=score(e1[nsite:]),
                 fixed_baselines=baselines,free_centers=[calib.cameras[j]for j in turned],
                 survey_center_shift_mm=(1000*np.linalg.norm(fitted-survey,axis=1)).tolist(),
                 focal_shift_px=(P[:,0]-lens[:,0]).tolist(),principal_shift_px=(P[:,2:4]-lens[:,2:4]).tolist(),
                 coordinate_system='未转向相机光心沿用勘测系米制坐标。其余光心差是估计量，非外部实测位移。另存四孔基座系变换。',**quality)
    save(out/'joint.json',details)
    table(out/'联合标定迭代.csv',['迭代','试探','初始代价','新代价','阻尼','归一化梯度','接受'],trace)
    with (out/'camera_models.npz').open('xb') as fp:
        np.savez(fp,T_static=calib.T,K_static=calib.K,distortion_static=calib.d,
                 T=T,K=corrected.K,distortion=corrected.d,T_base=tb,external_from_base=transform,
                 cameras=calib.cameras,training_frames=FRAMES[f],training_markers=m,training_inputs=dynamic,
                 held=validation_frames(),landmarks=landmarks,repeat=repeat,ground_external=X1[:nsite],
                 ground_base=xyz_base,anchors=np.array(names),fixed=fixed,turned=turned)
    print('联合标定开发段',details['dynamic_after'],'场地复测',details['repeated_scene_after'],flush=True)
    return corrected
