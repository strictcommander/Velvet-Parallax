"""原始轮廓峰与独立运动先验的联合最小化。缺测时刻不设位姿变量。"""
import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation
from field_calibration import distortion,centers
from back_pose import frontier
from motion_measure import increments,acceleration_jacobian,adjacent
from tracks import FRAMES,validation_frames
from reconstruction import table,save,summarize


def rotate(A,d):
    B=A.copy()
    B[:,:,:3]=Rotation.from_rotvec(d[:,:3]).as_matrix()@B[:,:,:3]
    B[:,:,3]+=d[:,3:]
    return B


class ContourProblem:
    """每个原图法线采样对应一个实测亮度峰。共线采样按整条边的等效信息量计权。"""
    def __init__(self,rows,sol,raw,offsets,shape,model,ticks):
        anchors,W,pix,shared=model
        self.rows=rows
        self.n=len(rows)
        self.origin=sol['poses'][rows]
        left,right=adjacent(rows,anchors)
        context=np.r_[np.asarray(left,int),rows,np.asarray(right,int)]
        self.ticks=ticks[context]
        self.first=len(left)
        self.total=np.concatenate((anchors[left],self.origin,anchors[right]))
        self.motion=len(self.total)>=3
        self.W=W*pix
        self.left=left
        self.right=right
        all_evidence=[]
        positions=[]
        pts,ref,h=shape
        self.length=pts.shape[1]
        T=sol['T']
        C=centers(T)
        self.lines=len(pts)
        for k,i in enumerate(rows):
            direction=sol['chosen_direction'][i]
            if direction not in (1,-1):
                raise ArithmeticError('缺少原图独立方向')
            start,end=offsets[0 if direction==1 else 1,i]
            if start<0 or end<=start:
                raise ArithmeticError('轮廓峰证据缺失')
            evidence=raw[start:end]
            cam,line,idx=evidence[:,:3].astype(int).T
            local=np.empty((len(evidence),3))
            for j in np.unique(cam):
                use=cam==j
                points=frontier(pts,ref,h,self.origin[k],C[j])
                local[use]=points[line[use],idx[use]]
            positions.append(local)
            all_evidence.append(evidence)
        self.borders=np.cumsum([0]+[len(row)for row in all_evidence])
        self.frame=np.repeat(np.arange(self.n),np.diff(self.borders))
        data=np.concatenate(all_evidence)
        self.cam,self.line=data[:,:2].astype(int).T
        self.xyz=np.concatenate(positions)
        self.R=T[self.cam,:,:3]
        self.trans=T[self.cam,:,3]
        self.lens=sol['P'][self.cam]
        self.normal=data[:,5:7]
        self.observation=data[:,10:12]
        self.amplitude=data[:,8]
        self.group=(self.frame*4+self.cam)*self.lines+self.line
        amount=np.bincount(self.group,weights=self.amplitude)
        # 同边、同机的采样共享几何偏差。使一条边的总信息量随采样密度增加而趋于有限。
        self.weight=self.amplitude/(1.+amount[self.group]*(shared/pix)**2)
        self.initial_error=data[:,7]

    def project(self,A,derivative):
        # 直接从待估三维位姿重新投影实体边缘。原始位姿只提供非线性初值，不作为残差目标。
        r=np.einsum('nij,nj->ni',A[self.frame,:,:3],self.xyz)
        world=r+A[self.frame,:,3]
        V=np.einsum('nij,nj->ni',self.R,world)+self.trans
        if np.any(V[:,2]<=0.):
            raise ArithmeticError('实体轮廓位于相机后方')
        if derivative:
            uv,D,_=distortion(V,self.lens,True,lens_jac=False)
            H=np.einsum('ij,ijk,ikl->il',self.normal,D,self.R)
            J=np.column_stack((np.cross(r,H),H))
        else:
            uv=distortion(V,self.lens)
            J=None
        return np.sum((uv-self.observation)*self.normal,axis=1),J

    def evaluate(self,A,derivative):
        e,J=self.project(A,derivative)
        value=(e/1.35)**2
        image=float(np.dot(self.weight,np.log1p(value))*1.35**2)
        motion=0.
        if derivative:
            w=self.weight/(1.+value)
            N=np.zeros((self.n*6,self.n*6))
            b=np.zeros(self.n*6)
            for j,(start,end) in enumerate(zip(self.borders[:-1],self.borders[1:])):
                s=slice(start,end)
                k=slice(6*j,6*j+6)
                JW=J[s].T*w[s]
                N[k,k]=JW@J[s]
                b[k]=-JW@e[s]
            blocks=N.reshape(self.n,6,self.n,6)[np.arange(self.n),:,np.arange(self.n),:]
            if np.linalg.matrix_rank(blocks).min()!=6:
                raise ArithmeticError('原图轮廓不具备独立位姿约束')
        if self.motion:
            states=self.total.copy()
            states[self.first:self.first+self.n]=A
            g=increments(states,self.ticks)@self.W.T
            motion=float(np.sum(g*g))
            if derivative:
                F=self.W@acceleration_jacobian(states,self.ticks)
                lhs=F.transpose(0,2,1)
                blocks=lhs@F
                gradient=(lhs@g[...,None])[...,0]
                for j in range(len(F)):
                    l=6*(j-self.first)
                    start=max(0,l)
                    end=min(6*self.n,l+18)
                    k=slice(start,end)
                    z=slice(start-l,end-l)
                    N[k,k]+=blocks[j,z,z]
                    b[k]-=gradient[j,z]
        if derivative:
            return N,b,image,motion,e
        return image+motion

    def solve(self):
        A=self.origin.copy()
        trace=[]
        for iteration in range(180):
            N,b,image,motion,e=self.evaluate(A,True)
            if iteration==0:
                np.testing.assert_allclose(e,-self.initial_error,rtol=0.,atol=1.e-7)
            band=np.zeros((min(18,len(b)),len(b)))
            for j in range(len(band)):
                band[j,:len(b)-j]=np.diagonal(N,j)
            d=solveh_banded(band,b,lower=True).reshape(self.n,6)
            diff=float(np.max(abs(d)))
            trace.append((iteration,image,motion,diff))
            if diff<1.e-7:
                break
            for j in range(24):
                trial=rotate(A,d*(.5**j))
                if self.evaluate(trial,False)<image+motion:
                    A=trial
                    break
            else:
                raise ArithmeticError(('联合测量目标未下降',self.rows[0],iteration,diff))
        else:
            raise ArithmeticError(('联合轮廓测量未收敛',self.rows[0],diff))
        # 同一原图判据再次核对，不准借运动项弥补不可观测帧。
        keep=(abs(e)<3.)&(self.amplitude>.5)
        support=np.bincount(self.group[keep],minlength=self.n*4*self.lines).reshape(self.n,4,self.lines)
        majority=support*2>=self.length
        wings=majority[:,:,5:].any(2).sum(1)
        tail=majority[:,:,:5].any(2).sum(1)
        good=(wings>=2)&(tail>=2)
        _,J=self.project(A,True)
        rank=[]
        for first,last in zip(self.borders[:-1],self.borders[1:]):
            use=keep[first:last]
            q=J[first:last][use]
            weight=self.amplitude[first:last][use]
            rank.append(np.linalg.matrix_rank((q.T*weight)@q))
        good&=np.asarray(rank)==6
        return A,good,support,trace


def groups(active):
    series=np.flatnonzero(active)
    if not len(series):
        return []
    held=validation_frames()
    cuts=(np.diff(series)!=1)|(held[series[1:]]!=held[series[:-1]])
    return np.split(series,np.flatnonzero(cuts)+1)


def solve_group(arguments):
    rows,sol,raw,offsets,shape,model,ticks=arguments
    problem=ContourProblem(rows,sol,raw,offsets,shape,model,ticks)
    poses,good,support,trace=problem.solve()
    return rows,poses,good,support,trace,problem.left,problem.right,problem.motion


def optimize(folder,independent,shape,model,pool):
    # 先封存无时间约束的双向解。后续联合求解仅在已经通过双向与几何判据的时刻建立变量。
    with (folder/'unconstrained.npz').open('xb')as fp:
        np.savez(fp,**independent)
    with np.load(folder/'evidence.npz')as data:
        raw=data['raw']
        index=data['offsets']
        ticks=data['relative_seconds'].mean(1)
    active=independent['valid']
    seed={key:independent[key]for key in ('poses','chosen_direction','T','P')}
    split=groups(active)
    def jobs():
        for seq in sorted(split,key=len,reverse=True):
            # 只发当前分段的独立边缘给计算进程。其余时刻不传入同一组的边缘目标函数。
            offsets=np.full_like(index,-1)
            pieces=[]
            end=0
            for i in seq:
                j=0 if seed['chosen_direction'][i]==1 else 1
                a,b=index[j,i]
                if a<0 or b<=a:
                    raise ArithmeticError('缺少本段原图证据')
                pieces.append(raw[a:b])
                offsets[j,i]=[end,end+b-a]
                end+=b-a
            yield seq,seed,np.concatenate(pieces),offsets,shape,model,ticks

    valid=np.zeros_like(active)
    applied=np.zeros_like(active)
    prior=np.zeros_like(active)
    joint=np.full_like(seed['poses'],np.nan)
    support=np.zeros_like(independent['support'])
    descriptions=[]
    logs=[]
    held=validation_frames()
    for rows,poses,good,count,trace,left,right,motion in pool.map(solve_group,jobs()):
        if held[rows].any() and (left or right):
            raise ArithmeticError('留出段错误引用了邻接标记')
        if applied[rows].any():
            raise ArithmeticError('轮廓段重复优化')
        applied[rows]=True
        prior[rows]=motion
        valid[rows]=good
        joint[rows]=poses
        support[rows]=count
        start,stop=int(FRAMES[rows[0]]),int(FRAMES[rows[-1]])
        descriptions.append(dict(first=start,last=stop,rows=len(rows),valid=int(good.sum()),
            held=bool(held[rows[0]]),time_prior=bool(motion),iterations=len(trace),
            left=FRAMES[left].tolist(),right=FRAMES[right].tolist()))
        logs.extend(([start,stop,*s]for s in trace))
    if not np.array_equal(active,applied) or (valid&~active).any():
        raise ArithmeticError('联合求解改变了独立轮廓观测范围')
    formal=joint.copy()
    formal[~valid]=np.nan
    displacement=np.linalg.norm(joint[:,:,3]-seed['poses'][:,:,3],axis=1)*1000.
    angular=np.full(len(FRAMES),np.nan)
    if active.any():
        rotation=joint[active,:,:3]@seed['poses'][active,:,:3].transpose(0,2,1)
        angular[active]=np.rad2deg(Rotation.from_matrix(rotation).magnitude())
    info=dict(independent=int(active.sum()),joint=int(valid.sum()),time_support=int((valid&prior).sum()),
              held_with_motion=int((valid&prior&held).sum()),failed=FRAMES[active&~valid].tolist(),
              movement_mm=summarize(displacement),rotation_deg=summarize(angular),
              groups=sorted(descriptions,key=lambda s:s['first']),
              note='原图双向候选与无约束判据见 unconstrained.npz。时间模型参与的姿态单列，不能视为独立的逐帧估计。留段不引用段内或相邻标记。')
    save(folder/'joint_measurement.json',info)
    table(folder/'轮廓运动联合迭代.csv',['起始帧','末帧','迭代','原图代价','运动代价','最大更新量'],logs)
    table(folder/'轮廓求解来源.csv',['帧号','留出时段','独立轮廓通过','加入运动项','联合通过','中心变化_mm','角度变化_deg'],
          ([int(FRAMES[i]),int(held[i]),int(active[i]),int(prior[i]),int(valid[i]),
            *([displacement[i],angular[i]]if active[i]else['',''])]for i in np.flatnonzero(independent['target'])))
    result=independent.copy()
    result.update(poses=formal,valid=valid,time_prior=valid&prior,independent_valid=active,
                  independent_poses=seed['poses'],joint_candidate=joint,joint_support=support,
                  motion_shift_mm=displacement,motion_shift_deg=angular)
    return result
