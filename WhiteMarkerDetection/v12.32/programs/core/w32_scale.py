"""按本折动态开发组估计像点协方差的共同倍率，锚点和留出观测不参与尺度估计。"""
import numpy as np
from scipy.special import gammaincinv
from w28_response import derivatives


def dispersion(T,P,layout,rows,X,ids,obs,index,frames,held):
    n=len(ids)
    present=ids>=0
    if (n==0 or X.shape!=(n,3) or obs.shape!=(*ids.shape,2) or not np.isfinite(X).all()
            or not np.array_equal(present,np.isfinite(obs).all(2)) or held[index].any()
            or np.any(present.sum(1)<2) or len(np.unique(ids[present]))!=present.sum()):
        raise ValueError('散布拟合需要完整、独立的多机开发观测')
    for i,c in zip(*np.nonzero(present)):
        row=rows[ids[i,c]]
        if (row['row']!=ids[i,c] or row['frame']!=frames[index[i]] or row['camera']!=c
                or not np.array_equal(row['point'],obs[i,c])):
            raise ValueError('散布估计的像点与开发行号不符')
    degree=2*present.sum(1)-3
    reference=2*gammaincinv(.5*degree,.5)
    # 对每个三维点消去会被自由三维位置吸收的残差分量。
    width=int(degree.max())
    eigen=np.ones((n,width))
    power=np.zeros((n,width))
    for k in np.unique(present.sum(1)):
        ix=np.flatnonzero(present.sum(1)==k)
        g,c=np.nonzero(present[ix])
        predicted,J,_=derivatives(X[ix[g]],c,T,P,layout)
        A=J.reshape(len(ix),2*k,3)
        if np.any(np.linalg.matrix_rank(A)!=3):
            raise ArithmeticError('开发组的局部三维位置不唯一')
        Q=np.linalg.qr(A,mode='complete')[0][:,:,3:]
        res=(obs[ix[g],c]-predicted).reshape(len(ix),2*k)
        y=(Q.swapaxes(1,2)@res[...,None])[...,0]
        C=np.linalg.inv(np.asarray([rows[r]['precision']for r in ids[ix[g],c]],float))
        left=Q.reshape(len(ix),k,2,-1)
        S=Q.swapaxes(1,2)@(C.reshape(len(ix),k,2,2)@left).reshape(Q.shape)
        lam,U=np.linalg.eigh((S+S.swapaxes(1,2))*.5)
        if not np.isfinite(lam).all() or (lam<=0).any():
            raise ArithmeticError('像点噪声在残差子空间内不正定')
        eigen[ix,:2*k-3]=lam
        power[ix,:2*k-3]=(U.swapaxes(1,2)@y[...,None])[...,0]**2
    # 每组的可辨残差自由度不同。与相应卡方中位数相比，再按训练组取中位数。
    ratio=(power/eigen).sum(axis=1)/reference
    factor=float(np.median(ratio))
    if not np.isfinite(ratio).all() or factor<=0:
        raise ArithmeticError('像点散布比例无正解')
    return ratio,degree,np.asarray(factor)


def calibrated(out,T,P,rows,a):
    from w30_joint import estimate
    with np.load(out/'标定分段.npz',allow_pickle=False)as z:
        layout={k:z[k]for k in ('parameter_camera','parameter_kind','parameter_component')}
        X=z['state_X'][int(z['anchor_groups']):]
        index=z['training_index']
    with np.load(out/'camera_models.npz',allow_pickle=False)as f:
        if not (np.array_equal(index,f['training_index']) and np.array_equal(T,f['T']) and np.array_equal(P,f['P'])):
            raise ValueError('标定轮次与开发训练组不一致')
        ratio,dof,factor=dispersion(T,P,layout,rows,X,f['training_rows'],f['training_pixels'],index,f['frames'],f['held'])
    # 只向估计器提供它在这一行实际请求的来源像点。保持传入记录和原有精度矩阵不变。
    class Source:
        def __getitem__(self,key):
            r=rows[key]
            return dict(r,precision=np.asarray(r['precision'])/factor)
    result=estimate(out,T,P,Source(),a)
    return dict(scale_ratio=ratio,scale_dof=dof,scale_factor=factor,
                **{'scaled_'+name:value for name,value in result.items()})
