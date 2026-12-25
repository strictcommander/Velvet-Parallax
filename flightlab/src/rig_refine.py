"""标定时间段联合优化。逐点模型与刚体模型分别拟合，保留块只作事后评估。"""
from rig_evidence import now,stats,scores,csvout,read_colmap,project,triangulate
from geometry import CAMS,LAB,FRAMES,MARKS,np,cv2,centers,validation_frames,legacy,Rotation
from body import camera,estimate,pnp,rigid3d,rigid
from pathlib import Path
from itertools import combinations
import json,sys
cv2.setNumThreads(1)
def skew(x):
    y=np.zeros((*x.shape,3))
    a,b,c=np.moveaxis(x,-1,0)
    y[...,0,1]=-c;y[...,0,2]=b
    y[...,1,0]=c;y[...,1,2]=-a
    y[...,2,0]=-b;y[...,2,1]=a
    return y
def pose_init(body,x,pts,T,P):
    # 三维和单机解只用于给最小二乘提供起点，没有把它们当作额外观测。
    visible=np.isfinite(x[...,0])
    seeds=[]
    good=np.isfinite(pts[:,0])
    if good.sum()>=3:seeds.append(rigid3d(body[good],pts[good]))
    for c in np.where(visible.sum(1)>=3)[0]:
        m=visible[c]
        # 近共面时单个最小二乘初始解可能落到另一分支。用所有非共线三点的实根组成统一候选集。
        K,dist=camera(P[c])
        for ids in combinations(np.flatnonzero(m),3):
            q=list(ids)
            n,w,t=cv2.solveP3P(body[q],x[c,q],K,dist,flags=cv2.SOLVEPNP_AP3P)
            for k in range(n):
                R=T[c,:,:3].T@cv2.Rodrigues(w[k])[0]
                center=T[c,:,:3].T@(t[k].ravel()-T[c,:,3])
                seeds.append(np.column_stack((R,center)))
        seeds.extend(pnp(body[m],x[c,m],T[c],P[c]))
    valid=[]
    for A in seeds:
        pred,z=project(rigid(body,A),T,P)
        if np.all(z.T[visible]>0) and np.all((centers(T)[visible.any(1)]-A[:,3])@A[:,2]<0):
            err=(pred.transpose(1,0,2)-x)[visible]
            valid.append((float((err*err).sum()),A))
    if not valid:raise ArithmeticError('初始位姿不满足正深度条件')
    return min(valid,key=lambda p:p[0])[1]
def shape_matrix():
    # 以主翼中点为原点，主翼沿正负 Y 轴，两尾点平均 Z 为零。
    # 刚体尺度及不对称均由观测决定，四点不强制共面。
    S=np.zeros((4,3,6))
    S[0,1,0]=-.5;S[1,1,0]=.5
    S[2,0,1]=S[2,1,2]=S[3,0,3]=S[3,1,4]=1.
    S[2,2,5]=1.;S[3,2,5]=-1.
    return S
def tangent(c):
    # 在相机对基线球面上建立正交切向基，第一对间距恒定。
    return np.linalg.svd(c[None],full_matrices=True)[2][1:].T
def makeT(rot,C):
    return np.concatenate((rot,-(rot@C[...,None])),axis=-1)
def combine(j,idx,n):
    block=np.zeros((n,*j.shape[1:]))
    np.add.at(block,idx,j)
    return block
class Bundle:
    def __init__(self,T,P,all_obs,rigid_mode,mode,skip=None):
        if np.linalg.norm(centers(T)[0])>1.e-7:raise ValueError('参考相机应位于原点')
        self.rigid=rigid_mode
        self.mode=mode
        self.d=6 if self.rigid else 3
        self.params={'fixed':(), 'free':(0,3), 'full':(0,1,2,3),'radial':(0,3,4),'distortion':(3,4)}[mode]
        self.g=17+4*len(self.params)+6*int(self.rigid)
        self.scale=np.linalg.norm(centers(T)[1])
        v=validation_frames() if skip is None else skip
        obs=all_obs[~v]
        visible=np.isfinite(obs[...,0])
        xy=obs.transpose(0,2,1,3)
        X,e=triangulate(xy,T,P)
        self.S=shape_matrix()
        R=T[:,:,:3].copy()
        C=centers(T)
        if self.rigid:
            B=estimate(T,P,all_obs,v)
            B=np.einsum('ijk,k->ij',self.S,np.linalg.lstsq(self.S.reshape(12,6),B.ravel(),rcond=None)[0])
            # 当前实现需要三角化的三个点，或单机至少出现三个点，且总观测不少于四个。
            use=((visible.sum(2).max(1)>=3)|((visible.sum(1)>=2).sum(1)>=3))&(visible.sum((1,2))>=4)
            ids=np.flatnonzero(use)
            poses=np.stack([pose_init(B,obs[i],X[i],T,P) for i in ids])
            local=poses[:,:,:3].copy(),poses[:,:,3].copy()
            self.i,self.c,self.m=np.nonzero(visible[ids])
            self.obs=obs[ids[self.i],self.c,self.m]
            self.train_frames=FRAMES[~v][ids[self.i]]
        else:
            mask=visible.sum(1)>=2
            pts=X[mask]
            assert np.isfinite(pts).all()
            B=None
            local=None,pts.copy()
            used=xy[mask]
            self.i,self.c=np.nonzero(np.isfinite(used[...,0]))
            self.m=np.nonzero(mask)[1][self.i]
            self.obs=used[self.i,self.c]
            self.train_frames=FRAMES[~v][np.nonzero(mask)[0][self.i]]
        self.n=len(local[1])
        if 4 in self.params:P=np.column_stack([P,np.zeros(4)])
        self.initial=R,C,P.copy(),B,local
        self.count=len(self.obs)
        assert not np.isin(self.train_frames,FRAMES[v]).any()
    def evaluate(self,state,jac):
        R,C,P,B,(U,D)=state
        i,c,m=self.i,self.c,self.m
        if self.rigid:
            a=(U[i]@B[m,:,None])[:,:,0]
            X=D[i]+a
        else:X=D[i]
        V=(R[c]@(X-C[c])[...,None])[...,0]
        if np.any(V[:,2]<=0):raise ArithmeticError('存在非正深度')
        z=V[:,2:3]
        u=V[:,:2]/z
        r2=(u*u).sum(1,keepdims=True)
        f,cx,cy,k=P[c,:4].T[:,:,None]
        k2=P[c,4:5] if P.shape[1]==5 else 0.
        h=1.+(k+k2*r2)*r2
        residual=u*(f*h)+P[c,1:3]-self.obs
        if not jac:return residual
        L=np.broadcast_to(np.eye(2,3),(len(c),2,3)).copy()
        L[:,:,2]=-u
        Q=((f*h/z)[:,:,None]*np.eye(2)+(2*f*(k+2*k2*r2)/z)[:,:,None]*(u[:,:,None]*u[:,None,:]))@L
        Y=Q@R[c]
        G=np.zeros((len(c),2,self.g))
        for j in (1,2,3):
            use=c==j
            G[use,:,3*(j-1):3*j]=-Q[use]@skew(V[use])
            if j==1:G[use,:,9:11]=-Y[use]@tangent(C[1])
            else:G[use,:,11+3*(j-2):11+3*(j-1)]=-Y[use]
        if self.params:
            lens=np.concatenate(((u*h)[...,None],np.broadcast_to(np.eye(2),(len(c),2,2)),(u*f*r2)[...,None],(u*f*r2*r2)[...,None]),axis=2)
            step=len(self.params)
            for j in range(4):
                use=c==j
                G[use,:,17+j*step:17+(j+1)*step]=lens[use][:,:,self.params]
        if self.rigid:
            G[:,:,-6:]=Y@U[i]@self.S[m]
            local=np.concatenate((-Y@skew(a),Y),axis=2)
        else:local=Y
        return residual,G,local
    def apply(self,state,global_step,local_step):
        R,C,P,B,(U,D)=state
        g=global_step
        R=R.copy()
        R[1:]=Rotation.from_rotvec(g[:9].reshape(3,3)).as_matrix()@R[1:]
        C=C.copy()
        C[1]+=tangent(C[1])@g[9:11]
        C[1]*=self.scale/np.linalg.norm(C[1])
        C[2:]+=g[11:17].reshape(2,3)
        P=P.copy()
        if self.params:P[:,self.params]+=g[17:17+4*len(self.params)].reshape(4,-1)
        if self.rigid:
            B=B+self.S@g[-6:]
            U=Rotation.from_rotvec(local_step[:,:3]).as_matrix()@U
        return R,C,P,B,(U,D+local_step[:,-3:])
    def check_jac(self):
        # 固定方向中心差分，验证相机、局部参数及基线约束的解析雅可比。
        rng=np.random.default_rng(7)
        g=rng.normal(size=self.g)
        local=rng.normal(size=(self.n,self.d))
        eps=1.e-6
        delta=[]
        for s in (1,-1):delta.append(self.evaluate(self.apply(self.initial,g*s*eps,local*s*eps),False))
        numeric=(delta[0]-delta[1])/(2*eps)
        _,G,L=self.evaluate(self.initial,True)
        predicted=G@g+(L@local[self.i,:,None])[:,:,0]
        diff=np.max(abs(numeric-predicted))
        if diff>5.e-5:raise ArithmeticError(f'雅可比误差 {diff}')
        return float(diff)

    def solve(self,trace):
        state=self.initial
        damping=.001
        # 分块消元求解阻尼最小二乘，局部三维点或单帧姿态互不耦合。
        for it in range(100):
            e,G,L=self.evaluate(state,True)
            value=float((e*e).sum())
            local_t=L.transpose(0,2,1)
            G2=G.reshape(-1,self.g)
            g=G2.T@e.ravel()
            H=G2.T@G2
            A=combine(local_t@L,self.i,self.n)
            W=combine(local_t@G,self.i,self.n)
            u=combine((local_t@e[...,None])[:,:,0],self.i,self.n)
            if np.linalg.matrix_rank(A).min()!=self.d:raise ArithmeticError('局部几何退化')
            d=np.arange(self.d)
            for trial in range(24):
                HH=H+damping*np.diag(np.diag(H))
                D=A.copy()
                D[:,d,d]*=1.+damping
                H2=np.linalg.solve(D,np.concatenate([W,u[...,None]],axis=2))
                F=W.reshape(-1,self.g).T@H2.reshape(-1,self.g+1)
                dg=np.linalg.solve(HH-F[:,:-1],F[:,-1]-g)
                dl=-H2@np.r_[dg,1.]
                cand=self.apply(state,dg,dl)
                err=self.evaluate(cand,False)
                new=float((err*err).sum())
                if not np.isfinite(new):raise ArithmeticError('目标函数非有限值')
                trace.append([it,trial,damping,value,new,new<value])
                if new<value:
                    state=cand
                    damping/=3.
                    if value-new<=1.e-10*value:return state
                    break
                damping*=10.
            else:raise ArithmeticError('未能找到下降方向')
        raise ArithmeticError('超过迭代上限')
def ground_frame(t,p,pixels):
    # 沿用原先两机测得的四角作为独立物理参照，同一组像素不得随标定候选变化。
    x,e=triangulate(pixels,t,p)
    mean=x.mean(0)
    _,s,V=np.linalg.svd(x-mean)
    up=V[-1]
    if (centers(t).mean(0)-mean)@up<0:up=-up
    a,b,c,d=x
    length=b-a+c-d
    side=length-(length@up)*up
    side/=np.linalg.norm(side)
    Q=np.stack((side,np.cross(up,side),up))
    R=t[:,:,:3]@Q.T
    T=makeT(R,(centers(t)-mean)@Q.T)
    assert np.allclose(T[:,:,:3]@T[:,:,:3].transpose(0,2,1),np.eye(3))
    return T,(x-mean)@Q.T,stats(e[np.isfinite(e)])
def experiment(out,mode,rigid_mode,all_obs,path):
    label=('body_' if rigid_mode else 'point_')+mode
    init=now()
    v=validation_frames()
    T,P,meta=read_colmap('rig03/'+('fixed' if mode in ('fixed','distortion') else 'free'),all_obs[~v])
    bundle=Bundle(T,P,all_obs,rigid_mode,mode)
    checked=bundle.check_jac()
    trace=[]
    solved=bundle.solve(trace)
    R,C,P,B,(U,D)=solved
    csvout(out,label+'_收敛.csv','迭代,试探,阻尼,上次平方和,新平方和,接受',trace)
    residual=bundle.evaluate(solved,False)
    train=stats(np.linalg.norm(residual,axis=1))
    T=makeT(R,C)
    base=np.load(LAB/'work/base.npz')
    T,ground,ed=ground_frame(T,P,base['corners'])
    names=dict(T=T,P=P,corners=base['corners'],ground=ground)
    if rigid_mode:names['body']=B
    with (out/(label+'.npz')).open('xb') as f:np.savez(f,**names)
    report=dict(started=init.isoformat(),source=path,model=label,derivative_max_error=checked,direct_training_observations=bundle.count,
                latent_groups=bundle.n,trained_frames=int(len(np.unique(bundle.train_frames))),train_px=train,intrinsics=P.tolist(),
                pair_a_m=float(np.linalg.norm(C[1]-C[0])),pair_b_m=float(np.linalg.norm(C[3]-C[2])),
                ground_reproject_px=ed,ground_max_nonplanar_mm=float(abs(ground[:,2]).max()*1000),body=B.tolist() if rigid_mode else None)
    for tag,obs in [('v5',legacy()),('v81',all_obs)]:
        metrics,_,_,_=scores(T,P,obs[v].transpose(0,2,1,3))
        report[tag]=metrics
    report['finished']=now().isoformat()
    with (out/(label+'.json')).open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
    m=report['v81']
    print(label,'train',round(train['rms'],5),'nobs',bundle.count,'hold95',round(m['reprojection']['total']['p95'],5),'LOO95',round(m['held_camera']['total']['p95'],5),
          'base2',round(report['pair_b_m'],6),'plane',round(report['ground_max_nonplanar_mm'],3),'span',round(m['spans']['main_right_tail_right']['p95_abs_deviation_mm'],3),
          'sec',round((now()-init).total_seconds(),2),flush=True)

def cross_validate(folder,all_obs,modes):
    # 外层每五个16帧块固定保留一块。内层在余下完整时间块上按80帧组分五折。
    # 初始相机来自外层既有 COLMAP，内层检验仅比较同一初值下的几何校准变体。
    # 拟合与验证均禁止用插值坐标，所有模型必须覆盖同一批复核点。
    # 部分时间块没有同时出现于三机的点，单折留一机数为零时统计留空。
    val=validation_frames()
    groups=(FRAMES-FRAMES[0])//80%5
    common=read_colmap('rig03/fixed',all_obs[~val])
    rows=[];all_rows=[]
    for method in modes:
        scheme,mode=method.split('_')
        all_re=[];all_loo=[]
        for j in range(5):
            skip=val|(groups==j)
            train=~skip
            test=(groups==j)&~val
            assert not np.any(test&train) and not np.any(test&val)
            bundle=Bundle(common[0],common[1],all_obs,scheme=='body',mode,skip)
            assert not np.isin(bundle.train_frames,FRAMES[test]).any()
            bundle.check_jac()
            solution=bundle.solve([])
            R,C,P=solution[:3]
            T=makeT(R,C)
            x=all_obs[test].transpose(0,2,1,3)
            m,X,loo,e=scores(T,P,x)
            rec=e[np.isfinite(e)]
            held=np.linalg.norm(loo,axis=-1)
            held=held[np.isfinite(held)]
            all_re.extend(rec.tolist())
            all_loo.extend(held.tolist())
            pp=float(np.linalg.norm(P[:,1:3]-common[1][:,1:3],axis=1).max())
            base=float(np.linalg.norm(C[3]-C[2]))
            rms=stats(np.linalg.norm(bundle.evaluate(solution,False),axis=-1))['rms']
            rows.append([method,j,bundle.count,len(rec),stats(rec).get('p95'),len(held),stats(held).get('p95'),pp,base,rms])
            print('fold',method,j,rows[-1][4],rows[-1][6],round(pp,1),round(base,5),flush=True)
        r=stats(all_re)
        l=stats(all_loo)
        part=rows[-5:]
        all_rows.append([method,r['n'],r['median'],r['p95'],r['rms'],l['n'],l['median'],l['p95'],l['rms'],max(row[7] for row in part),
                         min(row[8] for row in part),max(row[8] for row in part)])
        print('aggregate',method,np.round(all_rows[-1][1:],5),flush=True)
    assert len({(r[1],r[5]) for r in all_rows})==1
    csvout(folder,'内层时间交叉验证.csv','约束,折号,训练观测,重投影数量,重投影P95_px,留机数量,留机P95_px,主点最大漂移_px,第二对基线_m,训练均方根_px',rows)
    csvout(folder,'内层总体对比.csv','约束,重投影数量,中位_px,P95_px,均方根_px,留机数量,留机中位_px,留机P95_px,留机均方根_px,最大主点漂移_px,最小基线_m,最大基线_m',all_rows)

if __name__=='__main__':
    output=LAB/'work'/'rig_review'/now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    print(output,flush=True)
    path=LAB/'work/temporal_v81.npy'
    matrix=np.load(path)
    if sys.argv[1]=='cross':
        cross_validate(output,matrix,sys.argv[2:])
        sys.exit(0)
    for name in sys.argv[1:]:
        scheme,model=name.split('_')
        if scheme not in ('point','body'):raise ValueError('未知结构约束')
        experiment(output,model,scheme=='body',matrix,str(path.relative_to(LAB)))
