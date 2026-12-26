"""由独立场地和开发段原图对应做留段联合标定。只对优化目标使用平滑似然，逐点验收始终使用原像素。"""
from pathlib import Path
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from calib_scene import CAMS,FRAMES,VAL,session,save,write_table,update,now,centers,points
from calib_optics import triangulate,project,camera_frame,sum_groups,extrinsics
from calib_identify import CameraBundle,LENSES,station
from calib_ties import measurements,summary
from calib_blocks import evaluate
from calib_anchor import world
from calib_match import stats

class RobustCameraBundle(CameraBundle):
    """固定点按声明的逆方差做二次拟合，运动点的二维残差共同服从径向对称伪 Huber 似然。"""
    def __init__(self,T,P,x,lens='radial',fixed_centers=False,focal=False,*,markers=0,static_weight=4.,
                 loss='pseudo_huber',delta=.5):
        super().__init__(T,P,x,lens,fixed_centers,focal,markers=markers,static_weight=static_weight)
        if loss not in ('pseudo_huber','quadratic'):raise ValueError(loss)
        if not np.isfinite(delta) or delta<=0:raise ValueError('似然尺度需为有限正数')
        self.loss=loss
        self.delta=float(delta)
        self.dynamic=self.index[self.i]>=markers

    def transform(self,e,jac=False):
        # 以 q=sqrt(1+||e||²/d²) 记无量纲距离，目标 2d²(q-1)=||s e||²，s=sqrt(2/(q+1))。
        # 有理化避免接近零误差时的相消。固定地标令 z 为零，保持原二次项。
        z=e/self.delta
        z[~self.dynamic]=0.
        q=np.sqrt(1.+(z*z).sum(1))
        s=np.sqrt(2./(1.+q))
        residual=e*s[:,None]
        if not jac:return residual
        # 对 e 完整求导，包括 s 随观测变化的项。任意有限残差的径向和切向导数均为正。
        rank_one=z[:,:,None]*z[:,None,:]
        J=s[:,None,None]*(np.eye(2)-rank_one/(2*q*(q+1))[:,None,None])
        return residual,J,q

    def residual(self,state,jac=False):
        raw=super().residual(state,jac)
        if self.loss=='quadratic':return raw
        if not jac:return self.transform(raw)
        e,G,Y=raw
        r,J,_=self.transform(e,True)
        return r,J@G,J@Y

    def verify(self):
        # 原图投影含数千像素焦距，先按最大一阶像素变化归一化差分方向。
        rng=np.random.default_rng(71)
        g=rng.normal(size=self.d)
        h=rng.normal(size=(self.n,3))
        e,G,Y=super().residual(self.initial,True)
        raw=G@g+(Y@h[self.i,:,None])[...,0]
        scale=np.max(np.linalg.norm(raw,axis=1))
        if not scale>0:raise ArithmeticError('退化差分方向')
        g/=scale;h/=scale;raw/=scale
        r,J,H=self.residual(self.initial,True)
        direction=J@g+(H@h[self.i,:,None])[...,0]
        q=self.transform(e,True)[2] if self.loss=='pseudo_huber' else np.ones(len(e))
        grad=2*np.sum(e*raw,axis=1)/q
        np.testing.assert_allclose(2*np.sum(r*direction,axis=1),grad,rtol=1.e-8,atol=1.e-9)
        eps=min(1.e-4,self.delta*1.e-4)
        a,b=[self.residual(self.advance(self.initial,j*eps*g,j*eps*h)) for j in (-1,1)]
        numeric=(b-a)/(2*eps)
        err=float(np.max(abs(direction-numeric)))
        gradient=float(abs(np.sum(grad)-np.sum((a+b)*numeric))/max(1.,np.sum(abs(grad))))
        if not np.isfinite([err,gradient]).all() or max(err,gradient)>1.e-5:
            raise ArithmeticError(('二维残差雅可比或目标方向导数校验失败',err,gradient))
        record=dict(max_jacobian_error=err,relative_gradient_error=gradient)
        if self.loss=='pseudo_huber':
            objective,score,H=self.profile(e)
            np.testing.assert_allclose(objective,np.sum(r*r),atol=1.e-8,rtol=1.e-12)
            np.testing.assert_allclose(2*np.sum(score*raw,axis=1),grad,atol=1.e-9,rtol=1.e-9)
            lo=self.profile(e-eps*raw)[1];hi=self.profile(e+eps*raw)[1]
            curvature_error=float(np.max(abs((hi-lo)/(2*eps)-(H@raw[...,None])[...,0])))
            if not np.isfinite(curvature_error) or curvature_error>1.e-5:raise ArithmeticError('似然曲率与差分不符')
            record['curvature_error']=curvature_error
        return record


    def profile(self,e):
        z=e/self.delta
        z[~self.dynamic]=0.
        q=np.sqrt(1.+(z*z).sum(1))
        objective=float(np.sum(2.*(e*e).sum(1)/(1.+q)))
        u=z/q[:,None]
        # 直接对二维似然求梯度和曲率。半海森矩阵的两个特征值为 1/q 和 1/q³。
        return objective,e/q[:,None],(np.eye(2)-u[:,:,None]*u[:,None,:])/q[:,None,None]

    def fit(self,history):
        if self.loss=='quadratic':return super().fit(history)
        # 外层线性化几何投影，内层保留似然的二阶曲率，尤其是大误差方向。
        state=self.initial
        damping=1.e-3
        for outer in range(100):
            e,G,Y=super().residual(state,True)
            cost,gradient,curvature=self.profile(e)
            Gt=G.reshape(-1,self.d).T
            Yt=Y.transpose(0,2,1)
            HG=curvature@G
            H=Gt@HG.reshape(-1,self.d)
            v=Gt@gradient.ravel()
            L=sum_groups(Yt@(curvature@Y),self.i,self.n)
            W=sum_groups(Yt@HG,self.i,self.n)
            b=sum_groups(Yt@gradient[...,None],self.i,self.n)
            if np.any(np.linalg.matrix_rank(L)<3):raise ArithmeticError('多机点的三维位置不可辨识')
            # 阻尼使用未截断的原像素投影导数对角量，防止离群方向曲率极小时试探步过大。
            D=np.diag((Gt*Gt).sum(axis=1))
            E=sum_groups((Y*Y).sum(axis=1),self.i,self.n)
            S=np.concatenate((W,b),axis=2)
            def propose(lam):
                M=L.copy()
                M[:,np.arange(3),np.arange(3)]+=lam*E
                B=np.linalg.solve(M,S)
                F=W.reshape(-1,self.d).T@B.reshape(-1,self.d+1)
                A=H+lam*D-F[:,:-1]
                A=(A+A.T)*.5
                if not lam and np.linalg.matrix_rank(A)<self.d:raise ArithmeticError('相机几何不可辨识')
                g=np.linalg.solve(A,F[:,-1]-v)
                u=-B@np.r_[g,1.]
                dot=-g@v-np.sum(u*b[:,:,0])
                predicted=dot+lam*(g@D@g+np.sum(E*u*u))
                if not np.isfinite(predicted) or predicted<0:raise ArithmeticError('局部曲率计算异常')
                return g,u,predicted
            maximum=propose(0.)[2]
            if maximum<=1.e-10*cost+np.finfo(float).eps**2*(self.y*self.y).sum():
                R,C,P,X=state
                return extrinsics(R,C),P,X
            # 仅在未加阻尼模型接近驻点时结束。被拒绝的试探不计作收敛。
            factor=2.
            for inner in range(24):
                g,u,predicted=propose(damping)
                trial=self.advance(state,g,u)
                residual=self.residual(trial)
                new=float(np.sum(residual*residual))
                if not np.isfinite(new):raise ArithmeticError('似然非有限值')
                history.append([outer,inner,float(damping),cost,new,bool(new<cost)])
                if new<cost:
                    state=trial
                    ratio=(cost-new)/predicted
                    damping*=max(1./3.,1.-(2*ratio-1.)**3)
                    break
                damping*=factor
                factor*=2.
            else:raise ArithmeticError('阻尼求解未找到下降方向')
        raise ArithmeticError('伪 Huber 联合优化达到迭代上限')

def development(folder,stride=4,batch=32):
    # 根据时间分段推导开发批编号，不打开也不遍历留出批文件。
    if min(stride,batch)<1:raise ValueError('批长度和采样步长必须为正')
    groups=[];index=0
    for interval in np.split(FRAMES,np.flatnonzero(VAL[1:]!=VAL[:-1])+1):
        for offset in range(0,len(interval),batch):
            expected=interval[offset:offset+batch]
            if not VAL[int(expected[0]-FRAMES[0])]:
                path=Path(folder)/f'replay_{index:03d}.npz'
                f,x=measurements(path)
                np.testing.assert_array_equal(f,expected)
                take=(f-FRAMES[0])%stride==0
                if take.any():groups.append((index,f[take],x[take]))
            index+=1
    frames=np.concatenate([g[1] for g in groups])
    np.testing.assert_array_equal(frames,FRAMES[(~VAL)&((FRAMES-FRAMES[0])%stride==0)])
    if len(set(g[2].shape[1] for g in groups))!=1:raise ValueError('当前入口需要各批采用同一身份列布局')
    return frames,np.concatenate([g[2] for g in groups]),np.concatenate([np.full(len(f),i) for i,f,_ in groups])

def fit(out,label,base,args,f,x):
    T,P,names,markers,repeat=base
    raw=np.concatenate([markers,x.reshape(-1,len(T),2)])
    started=now()
    model=RobustCameraBundle(T,P,raw,args.method,args.fixed_centers,args.fit_focal,
                             markers=len(markers),static_weight=args.static_weight,loss=args.loss,delta=args.delta)
    derivative=model.verify()
    trace=[]
    t,p,_=model.fit(trace)
    camera_frame(t,p)
    for v in p:points(np.array([[a,b] for a in (0.,2047.5,4095.) for b in (0.,1499.5,2999.)]),v)
    X,e=triangulate(markers,t,p)
    tb,A=world(X,names,t)
    camera_frame(tb,p)
    err=np.linalg.norm(project(X,t,p)[0]-repeat,axis=-1)
    np.testing.assert_array_equal(np.isfinite(e),np.isfinite(err))
    accepted=[row[4] for row in trace if row[5]]
    if len(accepted)>1 and not np.all(np.diff(accepted)<0):raise ArithmeticError('优化目标未严格下降')
    audit=dict(stage=label,started=started,finished=now(),gradient=derivative,steps=len(accepted),trials=len(trace),
        objective_start=trace[0][3] if trace else None,objective_end=accepted[-1] if accepted else None,converged=True,
        fit_frames=f.tolist(),station_A=stats(e[np.isfinite(e)]),station_B=stats(err[np.isfinite(err)]),
        changed_angle_deg=np.degrees(Rotation.from_matrix(t[:,:,:3]@T[:,:,:3].transpose(0,2,1)).magnitude()).tolist(),
        center_movement_mm=(1000*np.linalg.norm(centers(t)-centers(T),axis=-1)).tolist(),lens_change=(p-P).tolist())
    update(out/'阶段日志.jsonl',audit)
    write_table(out/(label+'_优化.csv'),'迭代,试探,阻尼,前目标,后目标,接受',trace)
    np.savez(out/(label+'.npz'),T=t,P=p,T_base=tb,external_from_base=A,cameras=np.array(CAMS),coordinate_system='external_survey',
        anchors=np.array(names),xyz=X,obs_A=markers,obs_B=repeat,frames=f,static_A_error=e,static_B_error=err)
    return t,p,audit

def run(args,out):
    base=station(args.initial)
    with np.load(args.initial,allow_pickle=False) as seed:
        if 'frames' in seed or 'T_initial' not in seed:raise ValueError('只接受独立场地标定初值')
    frames,x,batch=development(args.replay,args.stride,args.batch)
    group=np.unique(batch)
    if not 2<=args.folds<=len(group):raise ValueError('各折至少需有一个完整开发批')
    fold=np.empty_like(batch)
    for j,part in enumerate(np.array_split(group,args.folds)):fold[np.isin(batch,part)]=j
    setup=dict(initial=str(args.initial.resolve()),replay=str(args.replay.resolve()),cameras=list(CAMS),stride=args.stride,
        method=args.method,loss=args.loss,delta=args.delta,static_weight=args.static_weight,fixed_centers=args.fixed_centers,
        fit_focal=args.fit_focal,frames=frames.tolist(),batch=batch.tolist(),fold=fold.tolist(),observed=int(np.isfinite(x[...,0]).sum()),
        interpretation='按开发批时间顺序分段，整段不参与该折相机拟合。重投影和留机按原像素全量最小二乘重新交会。对应在外部提供，不是盲测检测率。')
    save(out/'configuration.json',setup)
    print('开发段',len(group),len(frames),setup['observed'],flush=True)
    e,d,ref=evaluate(x,*base[:2])
    before=np.full_like(e,np.nan);held=np.full_like(d,np.nan)
    records=[]
    for j in range(args.folds):
        test=fold==j;name=f'fold_{j:03d}'
        t,p,meta=fit(out,name,base,args,frames[~test],x[~test])
        before[test],held[test],r=evaluate(x[test],t,p)
        item=dict(fit=meta,frames=frames[test].tolist(),reference=summary(e[test],d[test]),validation=r)
        save(out/(name+'_验证.json'),item)
        records.append(item)
        print(name,meta['steps'],r['reprojection'],r['held_fixed_match'],flush=True)
    np.testing.assert_array_equal(np.isfinite(e),np.isfinite(before))
    np.testing.assert_array_equal(np.isfinite(d),np.isfinite(held))
    t,p,model=fit(out,'cameras',base,args,frames,x)
    q,h,complete=evaluate(x,t,p)
    np.testing.assert_array_equal(np.isfinite(e),np.isfinite(q))
    np.testing.assert_array_equal(np.isfinite(d),np.isfinite(h))
    result=dict(reference=ref,validation=summary(before,held),fit=complete,calibration=model,folds=records,
        cameras={name:summary(before[...,c],held[...,c]) for c,name in enumerate(CAMS)})
    np.savez(out/'原像素逐项.npz',frames=frames,cameras=np.array(CAMS),batch=batch,fold=fold,obs=x.transpose(0,2,1,3),
        reference=e.transpose(0,2,1),reference_held=d.transpose(0,2,1),validation=before.transpose(0,2,1),
        validation_held=held.transpose(0,2,1),fit=q.transpose(0,2,1),fit_held=h.transpose(0,2,1))
    rows=[]
    for i,f in enumerate(frames):
        rows.append([f,batch[i],fold[i],np.isfinite(x[i,...,0]).sum(),np.isfinite(before[i]).sum(),(before[i]<=1).sum(),
            (before[i]>1).sum(),np.isfinite(held[i]).sum(),(held[i]<=1).sum(),(held[i]>1).sum()])
    write_table(out/'逐帧验证.csv','帧,批,折,原测量,交会,交会1px内,交会过1px,留机,留机1px内,留机过1px',rows)
    save(out/'相机评估.json',result)
    print('全部留段',result['validation'],'固定点B',model['station_B'],flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('initial',type=Path)
    cli.add_argument('replay',type=Path)
    cli.add_argument('--method',choices=LENSES,default='radial')
    cli.add_argument('--fixed-centers',action='store_true')
    cli.add_argument('--fit-focal',action='store_true')
    cli.add_argument('--static-weight',type=float,default=4.)
    cli.add_argument('--loss',choices=('quadratic','pseudo_huber'),default='pseudo_huber')
    cli.add_argument('--delta',type=float,default=.5,help='伪 Huber 似然像素尺度')
    cli.add_argument('--batch',type=int,default=32)
    cli.add_argument('--stride',type=int,default=4)
    cli.add_argument('--folds',type=int,default=3)
    cli.add_argument('--output',type=Path,required=True)
    options=cli.parse_args()
    with session('多段相机似然',options.output) as out:run(options,out)
