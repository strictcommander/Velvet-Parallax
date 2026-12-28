"""在既定标定与来源交会点处，求来源像点、三维位置和公共机位扰动的线性联合估计。"""
import numpy as np
from w28_response import derivatives


def joint(X,source,target,M,T,P,layout,source_pixels):
    n,k=source.shape
    if (k not in (2,3) or X.shape!=(n,3) or target.shape!=(n,) or source_pixels.shape!=(n,k,2)
            or (source<0).any() or (target<0).any() or (source>=len(T)).any() or (target>=len(T)).any()
            or (np.diff(np.sort(source,axis=1),axis=1)==0).any() or (source==target[:,None]).any()
            or M.shape!=(n,k,2,2) or not np.isfinite(source_pixels).all() or not np.isfinite(M).all()
            or not np.array_equal(M,M.swapaxes(2,3))):
        raise ValueError('联合预测的来源点与机位分界错误')
    predicted,J,G=derivatives(np.repeat(X,k,axis=0),source.ravel(),T,P,layout)
    left=np.linalg.cholesky(M).swapaxes(2,3)
    a=(left@J.reshape(n,k,2,3)).reshape(n,k*2,3)
    m=(left@G.reshape(n,k,2,-1)).reshape(n,k*2,-1)@layout['action'].T
    b=(left@(source_pixels-predicted.reshape(n,k,2))[...,None]).reshape(n,2*k,1)
    if (np.linalg.matrix_rank(a)!=3).any():
        raise ArithmeticError('来源组无法确定三维位移')
    # 对 ||A u + M v - b||² + ||v||² 消去自由三维位移 u，余下 2k-3 个独立约束。
    q,r=np.linalg.qr(a,mode='complete')
    first=q[:,:,:3].swapaxes(1,2)
    last=q[:,:,3:].swapaxes(1,2)
    D=last@m
    rhs=last@b
    H=np.eye(2*k-3)+D@D.swapaxes(1,2)
    v=D.swapaxes(1,2)@np.linalg.solve(H,rhs)
    u=np.linalg.solve(r[:,:3],first@(b-m@v))
    # 仅在来源解确定之后使用目标机参数，不使用目标像素。每组独立，v 不更新原标定。
    xy,U,B=derivatives(X,target,T,P,layout)
    response=B@layout['action'].T
    fixed=xy+(U@u)[:,:,0]
    answer=fixed+(response@v)[:,:,0]
    transfer=np.linalg.solve(r[:,:3].swapaxes(1,2),U.swapaxes(1,2)).swapaxes(1,2)
    sensitivity=response-transfer@first@m
    cross=sensitivity@D.swapaxes(1,2)
    cond=transfer@transfer.swapaxes(1,2)+sensitivity@sensitivity.swapaxes(1,2)
    cond-=cross@np.linalg.solve(H,cross.swapaxes(1,2))
    cond=(cond+cond.swapaxes(1,2))*.5
    objective=((a@u+m@v-b)**2).sum((1,2))+(v*v).sum((1,2))
    if (not all(np.isfinite(z).all()for z in (u,v,answer,cond,objective))
            or (np.linalg.eigvalsh(cond)<=0).any()):
        raise ArithmeticError('联合预测的局部估计无效')
    return answer,fixed,u[:,:,0],v[:,:,0],cond,objective


def estimate(out,T,P,rows,a):
    # 只用本折开发段给定的标定方向与来源机记录。原始交会和评分均已写完。
    with np.load(out/'标定分段.npz',allow_pickle=False) as f:
        layout={name:f[name] for name in ('parameter_camera','parameter_kind','parameter_component','action','full_action','block_index')}
    if not np.array_equal(layout['block_index'],a['block_index']):
        raise ValueError('开发时段与位姿响应顺序不符')
    n,h=len(a['target']),len(a['block_index'])
    valid=a['valid']
    size=(a['rows']>=0).sum(axis=1)
    result={}
    for key,prefix in (('action','joint_'),('full_action','full_joint_')):
        info=dict(layout,action=layout[key])
        if info['action'].shape!=(h,len(info['parameter_camera'])):
            raise ValueError('无效的标定扰动矩阵')
        fields=dict(xy=(2,),fixed=(2,),delta=(3,),coefficients=(h,),cov=(2,2),objective=())
        dst={name:np.full((n,*shape),np.nan) for name,shape in fields.items()}
        for k in (2,3):
            take=np.flatnonzero((size==k)&valid)
            for i in range(0,len(take),384):
                q=take[i:i+384]
                source=a['cameras'][q,:k]
                support=[[rows[r] for r in ids]for ids in a['rows'][q,:k]]
                for j,group in enumerate(support):
                    for b,s in enumerate(group):
                        if (s['row']!=a['rows'][q[j],b] or s['frame']!=a['frame'][q[j]]
                                or s['camera']!=source[j,b] or s['camera']==a['target'][q[j]]):
                            raise ValueError('联合估计误用了非来源观测')
                M=np.asarray([[s['precision'] for s in group]for group in support],float)
                y=np.asarray([[s['point'] for s in group]for group in support],float)
                solved=joint(a['xyz'][q],source,a['target'][q],M,T,P,info,y)
                for name,val in zip(fields,solved,strict=True):
                    dst[name][q]=val
        for name,value in dst.items():
            if not np.isfinite(value[valid]).all() or not np.isnan(value[~valid]).all():
                raise ArithmeticError('联合估计与原始来源组分母不符')
            result[prefix+name]=value
    return result
