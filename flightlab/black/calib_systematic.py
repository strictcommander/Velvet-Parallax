"""仅以本轮开发时段固定暗峰身份和独立场地标记做多机联合标定，所有输入均只读。"""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from calib_optics import camera_frame,cross_product,distortion,triangulate,project,tangent,extrinsics
from calib_identify import station
from calib_anchor import world
from calib_scene import centers,session,write_table,save,CAMS,FRAMES,VAL
from rigid_bundle import RigidBundle,ensure_rotation

class Profile:
    """固定每个原图暗峰的身份，联合拟合共享投影参数和各时刻独立位姿。"""
    def __init__(self,body,T,P,obs,pose,code='',*,landmarks=None,static_weight=4.):
        camera_frame(T,P)
        ensure_rotation(pose[:,:,:3])
        if code not in ('','EK','EKD','EKFD','RKD'):
            raise ValueError('不支持的相机约束')
        if landmarks is not None and (not code or not np.isfinite(static_weight) or static_weight<=0):
            raise ValueError('联合基准需要使用基线约束和有效的静态权重')
        self.landmarks=landmarks
        self.static_weight=static_weight
        self.code=code
        C=len(T)
        self.rb=rb=RigidBundle(T,P,obs,scale=1.)
        self.frame,self.cam,self.label=rb.f,rb.c,rb.b
        self.split=np.r_[0,1+np.flatnonzero(np.diff(self.frame)),len(self.cam)]
        self.sizes=np.diff(self.split)
        if len(self.sizes)!=len(pose):raise ValueError('位姿帧与像素不一致')
        self.initial=(body,T,P,pose)
        self.columns={}
        d=0
        for key,size in [('R',3*(C-1)),('T',3*(C-1)-1),('F',C),('K',C),('D',2*C)]:
            if key in code or ('E' in code and key in ('R','T')):
                self.columns[key]=np.arange(d,d+size)
                d+=size
        self.d=d

    def step(self,state,global_step,pose_step):
        B,T,P,H=(s.copy() for s in state)
        H[:,:,:3]=Rotation.from_rotvec(pose_step[:,:3]).as_matrix()@H[:,:,:3]
        H[:,:,3]+=pose_step[:,3:]
        if 'E' in self.code:
            loc=centers(T)
        for key,col in self.columns.items():
            v=global_step[col]
            if key=='R':
                T[1:]=Rotation.from_rotvec(v.reshape(-1,3)).as_matrix()@T[1:]
            elif key=='T':
                # 第一机固定。第二机仅沿以固定基线为半径的球面移动，其余机位三维移动。
                d=loc[1]-loc[0]
                new=d+tangent(d)@v[:2]
                loc[1]=loc[0]+new*(np.linalg.norm(d)/np.linalg.norm(new))
                loc[2:]+=v[2:].reshape(-1,3)
                T=extrinsics(T[:,:,:3],loc)
            elif key=='F':P[:,:2]*=np.exp(v[:,None])
            elif key=='K':P[:,4]+=v
            elif key=='D':P[:,6:8]+=v.reshape(-1,2)
        return B,T,P,H

    def terms(self,state,jac=False):
        B,T,P,H=state
        t,c,b=self.frame,self.cam,self.label
        r=(H[t,:,:3]@B[b,:,None])[...,0]
        X=(T[c,:,:3]@(r+H[t,:,3])[...,None])[...,0]+T[c,:,3]
        if np.any(X[:,2]<=0):raise ArithmeticError('试探位姿在相机后方')
        if not jac:return distortion(X,P[c])-self.rb.measured
        uv,G,K=distortion(X,P[c],True)
        A=G@T[c,:,:3]
        J=np.empty((len(c),2,6+self.d))
        J[:,:,:3]=-A@cross_product(r)
        J[:,:,3:6]=A
        Q=J[:,:,6:]
        Q.fill(0)
        self.camera_terms(Q,T,P,c,uv,G,K,X)
        return uv-self.rb.measured,J

    def camera_terms(self,Q,T,P,c,uv,G,K,X):
        for key,col in self.columns.items():
            if key=='R':U=-G@cross_product(X)
            elif key=='T':
                m=np.flatnonzero(c==1)
                loc=centers(T)
                U=-G@T[c,:,:3]
                Q[m[:,None],:,col[:2]]= (U[m]@tangent(loc[1]-loc[0])).transpose(0,2,1)
                s=np.flatnonzero(c>=2)
                if len(s):Q[s[:,None],:,col[2:].reshape(-1,3)[c[s]-2]]=U[s].transpose(0,2,1)
                continue
            elif key=='F':U=(uv-P[c,2:4])[...,None]
            elif key=='K':U=K[:,:,4:5]
            elif key=='D':U=K[:,:,6:8]
            dim=U.shape[-1]
            skip=int(key=='R')
            sel=np.flatnonzero(c>=skip)
            ix=col.reshape(-1,dim)[c[sel]-skip]
            Q[sel[:,None],:,ix]=U[sel].transpose(0,2,1)

    def static_terms(self,state,jac=False):
        _,T,P,_=state
        points=self.landmarks
        X,_=triangulate(points,T,P)
        ind,c=np.nonzero(np.isfinite(points[...,0]))
        Y=(T[c,:,:3]@X[ind,:,None])[...,0]+T[c,:,3]
        scale=np.sqrt(self.static_weight)
        if not jac:return scale*(distortion(Y,P[c])-points[ind,c])
        uv,G,K=distortion(Y,P[c],True)
        Q=np.zeros((len(c),2,self.d))
        self.camera_terms(Q,T,P,c,uv,G,K,Y)
        Z=G@T[c,:,:3]
        # 每个固定点的三维坐标都视作未知量。固定点对内外参的信息按点消去三维位置。
        starts=np.r_[0,1+np.flatnonzero(np.diff(ind)),len(c)]
        for lo,hi in zip(starts[:-1],starts[1:]):
            v=Z[lo:hi].reshape(-1,3)
            h=Q[lo:hi].reshape(-1,self.d)
            h-=v@np.linalg.solve(v.T@v,v.T@h)
        return scale*(uv-points[ind,c]),scale*Q

    def verify(self):
        r,J=self.terms(self.initial,True)
        np.testing.assert_allclose(r,self.rb.terms(self.initial[0],self.initial[3],True)[1],atol=1.e-8)
        rng=np.random.default_rng(135)
        u=rng.normal(size=self.d)
        v=rng.normal(size=(len(self.sizes),6))
        fast=(J[:,:,:6]@v[self.frame,:,None])[...,0]+J[:,:,6:]@u
        eps=1.e-3/np.max(abs(fast))
        plus=self.terms(self.step(self.initial,u*eps,v*eps))
        minus=self.terms(self.step(self.initial,-u*eps,-v*eps))
        err=np.max(abs((plus-minus)*.5-eps*fast))
        if not np.isfinite(err) or err>1.e-7:raise ArithmeticError(('解析导数未通过',err))
        if self.landmarks is not None:
            se,Q=self.static_terms(self.initial,True)
            first=2*np.sum(se*(Q@u))
            a,b=[self.static_terms(self.step(self.initial,j*eps*u,j*eps*v)) for j in (-1,1)]
            slope=np.sum((b+a)*(b-a))/(2*eps)
            if abs(first-slope)>1.e-5*(1+abs(first)):raise ArithmeticError(('基准项梯度不符',first,slope))
        return float(err)

    def fit(self):
        """观测二维范数取尺度 1 px 的伪 Huber。每步解析消去独立时刻的位姿，不采用初值罚项。"""
        state=self.initial
        lam=1.e-4
        trace=[]
        def cost(r):
            r2=(r*r).sum(1)
            return (2*r2/(1.+np.sqrt(1.+r2))).sum()
        for _ in range(60):
            e,J=self.terms(state,True)
            value=cost(e)
            z=np.sqrt(1.+(e*e).sum(1))
            s=e/z[:,None]
            C=(np.eye(2)-s[:,:,None]*s[:,None,:])/z[:,None,None]
            M=C@J
            normal=np.empty((len(self.sizes),6+self.d,6+self.d))
            for j,(lo,hi) in enumerate(zip(self.split[:-1],self.split[1:])):
                normal[j]=J[lo:hi].reshape(-1,6+self.d).T@M[lo:hi].reshape(-1,6+self.d)
            grad=np.add.reduceat(np.einsum('nij,ni->nj',J,s),self.split[:-1],axis=0)
            diag=np.add.reduceat(np.einsum('nij,nij->nj',J,J),self.split[:-1],axis=0)
            global_diag=np.diag(diag[:,6:].sum(0))
            A=normal[:,:6,:6]
            W=normal[:,:6,6:]
            B=normal[:,6:,6:].sum(0)
            p=grad[:,:6]
            b=grad[:,6:].sum(0)
            if self.landmarks is not None:
                se,Q=self.static_terms(state,True)
                value+=np.sum(se*se)
                q=Q.reshape(-1,self.d)
                S=q.T@q
                B+=S
                global_diag+=np.diag(np.diag(S))
                b+=q.T@se.ravel()
            if np.any(np.linalg.matrix_rank(A)<6):raise ArithmeticError('局部位姿秩不足')
            def propose(damping):
                al=A.copy()
                al[:,np.arange(6),np.arange(6)]+=damping*diag[:,:6]
                N=np.linalg.solve(al,np.concatenate((W,p[...,None]),axis=2))
                if self.d:
                    P=W.reshape(-1,self.d).T@N.reshape(-1,self.d+1)
                    D=B-P[:,:-1]+damping*global_diag
                    D=.5*(D+D.T)
                    if not damping:
                        scale=np.sqrt(np.diag(D))
                        if np.linalg.matrix_rank(D/scale[:,None]/scale[None,:])<self.d:
                            raise ArithmeticError('共享相机参数不可辨识')
                    da=np.linalg.solve(D,P[:,-1]-b)
                else:da=np.empty(0)
                dp=-N@np.r_[da,1.]
                gain=-(b@da+(p*dp).sum())+damping*(da@global_diag@da+(diag[:,:6]*dp**2).sum())
                if not np.isfinite(gain) or gain<0:raise ArithmeticError('局部曲率异常')
                return da,dp,gain
            improvement=propose(0.)[2]
            trace.append(float(value))
            if improvement<=value*1.e-10+np.finfo(float).eps**2*(self.rb.measured**2).sum():
                ensure_rotation(state[-1][:,:,:3])
                return state,trace
            factor=2.
            for inner in range(16):
                d,pstep,gain=propose(lam)
                trial=self.step(state,d,pstep)
                new=cost(self.terms(trial))
                if self.landmarks is not None:new+=np.sum(self.static_terms(trial)**2)
                if new<value:
                    state=trial
                    lam*=max(1./3.,1.-(2*(value-new)/gain-1.)**3)
                    break
                lam*=factor;factor*=2.
            else:raise ArithmeticError('尝试步未下降')
        raise ArithmeticError(('未达到数值收敛',trace[-3:]))

def stats(e):
    r=np.linalg.norm(e,axis=-1)
    if not np.isfinite(r).all():raise ArithmeticError('不可用投影结果')
    return np.r_[len(e),np.percentile(r,[50,95,99,100]),np.sqrt(np.mean(r*r)),(r<=1).sum(),(r>4).sum()]


def identity_input(data):
    f,H,T,P,B,x=(np.asarray(data[k]) for k in ('frames','pose','T','P','body','obs'))
    if f.ndim!=1 or not len(f) or np.any(np.diff(f)<=0) or not np.isin(f,FRAMES[~VAL]).all():
        raise ValueError('仅允许本轮、不重复、顺序排列的开发段')
    if 'cameras' in data:np.testing.assert_array_equal(data['cameras'],np.arange(len(CAMS)))
    if x.shape!=(len(f),len(CAMS),len(B),2) or H.shape!=(len(f),3,4):
        raise ValueError('黑点阵列需按本轮开发帧和全部原始机位排列')
    if not np.isfinite(B).all():raise ValueError('黑点结构必须完整')
    camera_frame(T,P)
    if np.isinf(x).any():raise ValueError('像素必须成对可测或成对缺失')
    seen=np.isfinite(x[...,0])
    np.testing.assert_array_equal(seen,np.isfinite(x[...,1]))
    if 'ids' in data:np.testing.assert_array_equal(seen,data['ids']>=0)
    active=seen.any(axis=(1,2))
    if not active.any() or not np.isfinite(H[active]).all() or not np.isnan(H[~active]).all():
        raise ValueError('未解帧与原始测量状态不一致')
    return f,H,T,P,B,x,active

def validate_anchor(T,T0):
    np.testing.assert_allclose(T[0],T0[0],rtol=0,atol=1.e-8)
    C0=centers(T0)
    distance=np.linalg.norm(C0[1]-C0[0])
    if not distance>0:raise ValueError('第一对机位基线长度必须大于零')
    C=centers(T)
    np.testing.assert_allclose(np.linalg.norm(C[1]-C[0]),distance,rtol=0,atol=1.e-8)
    return float(distance)

def refine(data,station_path,output,*,stride=4,method='EKD',static_weight=4.):
    """在原始开发段固定身份上联合独立场地；返回新机位与同结构全开发段位姿，不重写已有数据。"""
    if not isinstance(stride,int) or stride<1 or method not in ('EK','EKD','EKFD','RKD'):
        raise ValueError('步长、相机模型需显式指定')
    f,H,T,P,B,x,used=identity_input(data)
    T0,_,names,A,S=station(station_path)
    baseline=validate_anchor(T,T0)
    take=used&((f-FRAMES[0])%stride==0)
    if not take.any():raise ValueError('按步长采样后无开发帧')
    with session('固定观测与场地联合标定',output) as folder:
        train=Profile(B,T,P,x[take],H[take],method,landmarks=A,static_weight=static_weight)
        derivative=train.verify()
        (E,t,p,_),trace=train.fit()
        np.testing.assert_array_equal(B,E)
        validate_anchor(t,T0)
        from calib_scene import points
        for lens in p:
            points(np.array([[a,b] for a in (0.,2047.5,4095.) for b in (0.,1499.5,2999.)]),lens)
        X,e=triangulate(A,t,p)
        tb,R=world(X,names,t)
        camera_frame(tb,p)
        Y=(X-R[:3,3])@R[:3,:3]
        check=project(X,t,p)[0]
        np.testing.assert_allclose(check,project(Y,tb,p)[0],rtol=0,atol=1.e-8)
        b=np.linalg.norm(check-S,axis=-1)
        np.testing.assert_array_equal(np.isfinite(e),np.isfinite(b))
        np.savez(folder/'cameras.npz',T=t,P=p,T_base=tb,external_from_base=R,cameras=np.array(CAMS),
            coordinate_system='external_survey',anchors=np.array(names),xyz=X,xyz_base=Y,
            obs_A=A,obs_B=S,frames=f[take],static_A_error=e,static_B_error=b)
        predict=Profile(B,t,p,x[used],H[used])
        fitted,steps=predict.fit()
        newH=H.copy()
        newH[used]=fitted[-1]
        before=predict.terms((B,T,P,H[used]))
        after=predict.terms(fitted)
        np.savez_compressed(folder/'逐项检查.npz',frames=f[used],frame_index=predict.frame,camera=predict.cam,
            label=predict.label,before=before,after=after,pose=newH[used])
        details=dict(station=str(Path(station_path).resolve()),method=method,stride=stride,static_weight=static_weight,
            dynamic_scale_px=1.,fit_frames=f[take].tolist(),fit_pixels=len(train.frame),derivative_error=derivative,
            all_pixel_fields=['观测','中位','P95','P99','最大','均方根','一像素内','超四像素'],
            all_pixels_before=stats(before).tolist(),all_pixels_after=stats(after).tolist(),baseline_m=baseline,
            station_B=stats((check-S)[np.isfinite(b)]).tolist(),
            center_change_mm=(1000*np.linalg.norm(centers(t)-centers(T),axis=1)).tolist(),
            station_center_change_mm=(1000*np.linalg.norm(centers(t)-centers(T0),axis=1)).tolist(),
            global_steps=trace,pose_steps=steps)
        save(folder/'联合收敛.json',details)
    return dict(T=t,P=p,body=B.copy(),pose=newH)

def cross_validate(result,anchor,output,methods,stride,static_weight=4.):
    with np.load(result,allow_pickle=False) as data:
        f,H,T,P,B,x,active=identity_input(data)
        np.testing.assert_array_equal(f,FRAMES[~VAL])
        ids=data['ids']
    f,H,x=f[active],H[active],x[active]
    groups=(f-FRAMES[0])//16
    folds=groups%3
    I,c,b=np.nonzero(np.isfinite(x[...,0]))
    T0,_,names,X,Y=station(anchor)
    validate_anchor(T,T0)
    part=np.arange(len(X))%3
    def stationary(t,p,select=None):
        xyz,_=triangulate(X,t,p)
        a=project(xyz,t,p)[0]
        m=np.isfinite(Y[...,0])
        if select is not None:m&=select[:,None]
        return stats(a[m]-Y[m])
    model=Profile(B,T,P,x,H)
    e=model.terms(model.initial)
    baseline=stationary(T,P)
    print('原解和固定基准复测',np.round(stats(e),4),np.round(baseline,4))
    traces={};rows=[];save_data=dict(frames=f,frame_index=I,cameras=c,labels=b,ids=ids[active][I,c,b],initial=e)
    for method in methods:
        target=np.full_like(e,np.nan)
        station_error=np.full_like(X,np.nan)
        for fold in range(3):
            take=(folds!=fold)&((f-FRAMES[0])%stride==0)
            test=folds==fold
            model=Profile(B,T,P,x[take],H[take],method,landmarks=X[part!=fold],static_weight=static_weight)
            diff=model.verify()
            state,trace=model.fit()
            B1,T1,P1,_=state
            validate_anchor(T1,T0)
            trial=Profile(B1,T1,P1,x[test],H[test])
            new,history=trial.fit()
            r=trial.terms(new)
            use=test[I]
            np.testing.assert_array_equal(trial.rb.measured,x[I[use],c[use],b[use]])
            target[use]=r
            check=stationary(T1,P1,part==fold)
            pos=triangulate(X[part==fold],T1,P1)[0]
            station_error[part==fold]=project(pos,T1,P1)[0]-Y[part==fold]
            original=stationary(T,P,part==fold)
            shift=1000*np.linalg.norm(centers(T)-centers(T1),axis=1)
            label=method+str(fold)
            print(label,'迭代次数',len(trace),len(history),'开发段',np.round(stats(e[use]),4),np.round(stats(r),4),'留点场地',np.round(original,4),np.round(check,4),'光心偏移mm',np.round(shift,3))
            traces[label]=dict(derivative_error=diff,train=trace,evaluation=history,station=check.tolist(),baseline=original.tolist(),center_mm=shift.tolist(),T=T1.tolist(),P=P1.tolist())
        print(method,'三折合计',np.round(stats(target),5))
        np.testing.assert_array_equal(np.isfinite(station_error),np.isfinite(X))
        print(method,'独立留点场地',np.round(stats(station_error[np.isfinite(X[...,0])]),5))
        save_data[method+'_station']=station_error
        save_data[method]=target
        for group in np.unique(groups):
            mask=groups[I]==group
            for cam in range(len(T)):
                keep=mask&(c==cam)
                if keep.any():rows.append([method,int(group),CAMS[cam],*stats(e[keep]),*stats(target[keep])])
    np.savez_compressed(output/'对应误差.npz',**save_data)
    save(output/'分折拟合.json',dict(anchor=str(anchor),result=str(result),stride=stride,static_weight=static_weight,initial_static=baseline.tolist(),models=traces))
    basic=['观测','中位','P95','P99','最大','均方根','一像素内','超四像素']
    write_table(output/'逐段每机.csv',','.join(['方法','块号','相机']+['原'+k for k in basic]+['试验'+k for k in basic]),rows)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('result',type=Path)
    cli.add_argument('anchor',type=Path)
    cli.add_argument('--model',action='append',choices=('EK','EKD','EKFD','RKD'),required=True)
    cli.add_argument('--static-weight',type=float,default=4.)
    cli.add_argument('--stride',type=int,default=4)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if args.stride<1 or len(args.model)!=len(set(args.model)):raise ValueError('步长、参数列表有误')
    with session('跨时段像差验证',args.output) as output:
        cross_validate(args.result,args.anchor,output,args.model,args.stride,args.static_weight)
