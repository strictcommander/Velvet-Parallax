"""在本轮开发曝光中估计轮廓采样相关尺度和真实飞行的加速度二阶矩。"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import ndtri
from tracks import FRAMES,validation_frames
from back_geometry import blind_mask,skew
from reconstruction import save


def edge_scales(folder):
    # 沿同一条边做相邻差分，近似消除共同偏移，再用整条剖面残差的中位数估计共同波动。
    with np.load(folder/'profiles.npz')as f,np.load(folder/'lines.npz')as g:
        grad=f['grad']
        delta=g['lines']-f['pairs']
        N,L,n=grad.shape[:3]
        u=(np.arange(n)+.5)/n
        shift=delta[:,0,None,:]*(1.-u[:,None])+delta[:,1,None,:]*u[:,None]
        expected=(grad*shift).sum(3)-abs(grad[...,2])*float(g['half_depth'])
        ids=g['observations']
        raw=np.full(expected.size,np.nan)
        w=np.full(expected.size,np.nan)
        raw[ids]=g['offset']-expected.ravel()[ids]
        amp=g['amplitude']
        w[ids]=amp**2/(amp**2+4.**2)
        r=raw.reshape(N*L,n)
        rel=w.reshape(N*L,n)
        pair=np.diff(r,axis=1)/np.sqrt(1./rel[:,1:]+1./rel[:,:-1])
        pix=float(np.nanmedian(abs(pair))/ndtri(.75))
        use=np.isfinite(r).any(1)
        common=np.nanmedian(r[use],axis=1)
        shared=float(np.median(abs(common))/ndtri(.75))
        if not np.isfinite([pix,shared]).all() or pix<=0. or shared<=0.:
            raise ArithmeticError('亮边噪声不可测')
        return pix,shared


def increments(poses,ticks):
    dt=np.diff(ticks)
    if np.any(dt<=0.):
        raise ArithmeticError('曝光时间顺序错误')
    rot=Rotation.from_matrix(poses[1:,:,:3]@poses[:-1,:,:3].transpose(0,2,1)).as_rotvec()
    trans=np.diff(poses[:,:,3],axis=0)
    speed=np.concatenate((rot,trans),axis=1)/dt[:,None]
    return (speed[1:]-speed[:-1])*2./(dt[1:]+dt[:-1])[:,None]


def motion_metadata(folder,ref,obs,ticks,excluded):
    blocked=blind_mask()|validation_frames()|excluded
    good=np.zeros_like(blocked)
    good[~blocked]=np.isfinite(ref[~blocked]).all((1,2))
    trips=np.zeros_like(good)
    trips[good]=(np.isfinite(obs[good,...,0]).sum(1)>=2).sum(1)>=3
    centers=np.flatnonzero(trips[:-2]&trips[1:-1]&trips[2:])+1
    if len(centers)<6:
        raise ArithmeticError('缺少独立三维标记支撑的连续三帧')
    values=np.vstack([increments(ref[j-1:j+2],ticks[j-1:j+2])for j in centers])
    moment=values.T@values/len(values)
    if np.linalg.matrix_rank(moment)<6:
        raise ArithmeticError('六维运动二阶矩不满秩')
    pix,shared=edge_scales(folder)
    W=np.linalg.solve(np.linalg.cholesky(moment),np.eye(6))
    anchors=np.full_like(ref,np.nan)
    anchors[good]=ref[good]
    save(folder/'motion_model.json',dict(triplets=len(centers),samples=len(anchors[good]),
        pixel_mad_normalized_px=pix,edge_mad_normalized_px=shared,
        acceleration_rms=np.sqrt(np.diag(moment)).tolist(),
        note='仅使用连续三帧各至少三个多机点的开发时刻估计二阶矩。前3项为空间角加速度 rad/s²，后3项为位置加速度 m/s²。时间取各机相对首帧曝光的秒数均值。'))
    with (folder/'motion_model.npz').open('xb')as fp:
        np.savez(fp,frames=FRAMES,held=validation_frames(),blocked=blocked,anchor_mask=good,
                 clock_s=ticks,centers=FRAMES[centers],acceleration=values,moment=moment,
                 sigma_pixel=pix,sigma_edge=shared)
    return anchors,W,pix,shared


def inverse_jacobians(q):
    # 对数映射对相邻时刻左乘转角的解析导数。小角度时取可去奇点的泰勒展开。
    angle=np.linalg.norm(q,axis=-1)
    W=skew(q)
    small=angle<np.finfo(float).eps**.25
    gain=np.empty_like(angle)
    x=angle[small]**2
    gain[small]=1./12.+x/720.+x*x/30240.
    theta=angle[~small]
    gain[~small]=(1.-.5*theta/np.tan(.5*theta))/theta**2
    S=np.eye(3)+gain[:,None,None]*(W@W)
    return S-.5*W,S+.5*W


def acceleration_jacobian(poses,ticks):
    # 每个三时刻方程只涉及相邻的三个六维刚体状态，外部锚点在消元时固定。
    dt=np.diff(ticks)
    q=Rotation.from_matrix(poses[1:,:,:3]@poses[:-1,:,:3].transpose(0,2,1)).as_rotvec()
    jl,jr=inverse_jacobians(q)
    left=np.zeros((len(dt),6,6))
    right=np.zeros_like(left)
    left[:,:3,:3]=-jr
    right[:,:3,:3]=jl
    left[:,3:,3:]=-np.eye(3)
    right[:,3:,3:]=np.eye(3)
    left/=dt[:,None,None]
    right/=dt[:,None,None]
    J=np.concatenate((-left[:-1],left[1:]-right[:-1],right[1:]),axis=2)
    return J*2./(dt[1:]+dt[:-1])[:,None,None]


def adjacent(rows,anchors):
    first,last=int(rows[0]),int(rows[-1])
    split=validation_frames()
    if not np.all(split[rows]==split[first]) or np.any(np.diff(rows)!=1):
        raise ArithmeticError('运动求解跨越隔离边界')
    left=[]
    right=[]
    # 预留时段绝不接收任何标记姿态。开发时段的外部锚点必须是连续、真实的邻接测量。
    if not split[first]:
        for j in (first-1,first-2):
            if j<0 or split[j] or not np.isfinite(anchors[j]).all():
                break
            left.insert(0,j)
        for j in (last+1,last+2):
            if j>=len(split) or split[j] or not np.isfinite(anchors[j]).all():
                break
            right.append(j)
    return left,right
