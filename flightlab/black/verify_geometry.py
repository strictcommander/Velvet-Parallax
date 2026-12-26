"""独立复核多机黑点。只接收本轮数组，不读取任何结果目录或参考轨迹。"""
from itertools import combinations
import numpy as np

_EPS = np.finfo(float).eps
_TOL = np.sqrt(_EPS)


def _check_array(value, size, label):
    a = np.asarray(value, dtype=float)
    if a.shape[-len(size):] != size:
        raise ValueError(f'{label} 数组末尾维度应为 {size}')
    axes = tuple(range(-len(size), 0))
    if not (np.isfinite(a).all(axis=axes) | np.isnan(a).all(axis=axes)).all():
        raise ValueError(f'{label} 只能全为有限数或整项 NaN')
    return a


def _check_rotation(matrices):
    r = np.asarray(matrices)
    tol = max(_TOL, 64*np.finfo(r.dtype).eps) if r.dtype.kind == 'f' else _TOL
    q = r.astype(float)
    if np.any(np.abs(q @ q.swapaxes(-1,-2)-np.eye(3)) > tol) or np.any(np.abs(np.linalg.det(q)-1) > tol):
        raise ValueError('旋转矩阵未通过正交性与方向检查')


def _calibration(T, P):
    t, p = np.asarray(T, dtype=float), np.asarray(P, dtype=float)
    if t.ndim != 3 or t.shape[1:] != (3,4) or len(t)<2 or p.shape != (len(t),9):
        raise ValueError('需要至少两台相机的 3×4 外参和 9 个内参')
    _check_rotation(np.asarray(T)[...,:3])
    if not (np.isfinite(t).all() and np.isfinite(p).all() and (p[:,:2]>0).all()):
        raise ValueError('相机焦距或内外参无效')
    return t,p


def _distort(xy, p, jacobian):
    # 原图零基像素。径向 k1,k2,k3 和切向 p1,p2 在归一化相机平面计算。
    x, y = xy[...,0], xy[...,1]
    k1, k2, p1, p2, k3 = p[:,4:].T
    rr = x*x+y*y
    k = 1+rr*(k1+rr*(k2+rr*k3))
    q = np.stack((x*k+2*p1*x*y+p2*(rr+2*x*x),
                  y*k+p1*(rr+2*y*y)+2*p2*x*y), axis=-1)
    if not jacobian:
        return q
    d = 2*(k1+rr*(2*k2+rr*3*k3))
    u = x*y*d+2*(p1*x+p2*y)
    h = np.stack((k+x*x*d+2*p1*y+6*p2*x, u, u, k+y*y*d+6*p1*y+2*p2*x),axis=-1)
    return q, h.reshape(*xy.shape,2)


def _project(xyz, t, p, jacobian=False):
    v = np.einsum('...j,cij->...ci', xyz, t[:,:,:3]) + t[:,:,3]
    z = v[...,2]
    xy = np.divide(v[...,:2], z[...,None], out=np.full_like(v[...,:2],np.nan), where=z[...,None]>0)
    if jacobian:
        q, h = _distort(xy,p,True)
    else:
        q = _distort(xy,p,False)
    pixels = q*p[:,:2]+p[:,2:4]
    if not jacobian:
        return pixels, z
    depth = np.where(z>0,z,np.nan)
    projection = (t[:,:2,:3]-xy[...,None]*t[:,2:3,:3])/depth[...,None,None]
    return pixels, z, (h*p[:,:2,None]) @ projection


def project(X, T, P):
    """世界坐标 (...,3) 转为 (...,C,2) 像素和 (...,C) 深度。非正深度无像素结果。"""
    return _project(_check_array(X,(3,),'世界点'), *_calibration(T,P))


def _rays(uv, t, p):
    known = np.isfinite(uv[...,0])
    target = np.where(known[...,None],(uv-p[:,2:4])/p[:,:2],0.)
    xy = target.copy()
    active = known.copy()
    good = np.zeros_like(active)
    # 牛顿反解畸变。逐条记录未收敛或局部不可逆的射线，不将其改成无畸变输入。
    with np.errstate(over='ignore',invalid='ignore'):
        for _ in range(64):
            q,h = _distort(xy,p,True)
            r = q-target
            a,b,c,d = h[...,0,0], h[...,0,1],h[...,1,0],h[...,1,1]
            det = a*d-b*c
            active &= np.isfinite(det) & (a>0) & (det > 2*_EPS*np.sum(h*h,axis=(-2,-1)))
            hit = active & (np.max(np.abs(r*p[:,:2]),axis=-1) <= _TOL)
            good |= hit
            active &= ~hit
            if not active.any():
                break
            dx = np.stack((d*r[...,0]-b*r[...,1], a*r[...,1]-c*r[...,0]),axis=-1)
            xy[active] -= dx[active]/det[active,None]
    unit = np.concatenate((np.where(good[...,None],xy,0.),np.ones_like(xy[...,:1])),axis=-1)
    unit = np.einsum('...ci,cij->...cj',unit,t[:,:,:3])
    unit /= np.linalg.norm(unit,axis=-1,keepdims=True)
    return unit, known, good


def _rank(s, rows):
    return (s > s[...,:1]*np.maximum(rows,s.shape[-1])[...,None]*_EPS).sum(-1)


def _least_squares(A, y, rows):
    # 直接分解观测矩阵，避免先求正规方程再判断秩。
    u,s,vt = np.linalg.svd(A,full_matrices=False)
    rank = _rank(s,rows)
    good = rank == A.shape[-1]
    delta = np.full((len(A),A.shape[-1]),np.nan)
    z = np.einsum('bij,bi->bj',u[good],y[good])/s[good]
    delta[good] = np.einsum('bij,bi->bj',vt[good],z)
    condition = np.divide(s[:,0],s[:,-1],out=np.full(len(s),np.inf),where=good)
    return delta,rank,condition


def _refine(xyz, pixels, rays, t, p, status):
    # 在原图像素上最小化所有已知观测的平方残差。步长按 Armijo 充分下降条件确定。
    condition = np.full(len(xyz),np.nan)
    count = np.zeros(len(xyz),np.int16)
    centers = -np.einsum('cij,ci->cj',t[:,:,:3],t[:,:,3])
    active = np.flatnonzero(status=='pending')
    for _ in range(64):
        if not len(active):
            break
        q,z,j = _project(xyz[active],t,p,True)
        visible = rays[active]
        front = ((z>0)|~visible).all(1)
        status[active[~front]] = 'behind_camera'
        active = active[front]
        if not len(active):
            break
        seen = visible[front]
        A = np.where(seen[...,None,None],j[front],0.).reshape(-1,2*len(t),3)
        error = np.where(seen[...,None],pixels[active]-q[front],0.).reshape(-1,2*len(t))
        step, rank, cond = _least_squares(A,error,2*seen.sum(1))
        condition[active] = cond
        count[active] += 1
        fit = rank==3
        status[active[~fit]] = 'pixel_rank_deficient'
        slope = np.sum(np.einsum('bij,bj->bi',A,step)**2,axis=1)
        value = np.sum(error*error,axis=1)
        # 相对步长参照参与观测的相机距离，不受世界坐标系的平移与长度单位影响。
        ranges = np.linalg.norm(xyz[active,None,:]-centers,axis=-1)
        small = np.linalg.norm(step,axis=1)<=_TOL*np.max(np.where(seen,ranges,0.),axis=1)
        done = fit & (small | (slope<=_EPS*np.maximum(1.,value)))
        status[active[done]] = 'ok'
        todo = fit & ~done
        accepted = np.zeros_like(todo)
        for power in range(32):
            idx = np.flatnonzero(todo & ~accepted)
            if not len(idx):
                break
            frac = 2.**(-power)
            test = xyz[active[idx]] + frac*step[idx]
            pred,depth = _project(test,t,p)
            use = seen[idx]
            cost = np.sum(np.where(use[...,None],pixels[active[idx]]-pred,0.)**2,axis=(1,2))
            take = ((depth>0)|~use).all(1) & (cost<=value[idx]-2.e-4*frac*slope[idx])
            accepted[idx[take]] = True
            xyz[active[idx[take]]] = test[take]
        status[active[todo & ~accepted]] = 'no_descent'
        active = active[accepted]
    status[active] = 'not_converged'
    return condition,count


def _triangulate_batch(uv,t,p):
    direction,use,good = _rays(uv,t,p)
    n = len(uv)
    centers = -np.einsum('cij,ci->cj',t[:,:,:3],t[:,:,3])
    rows = use.sum(1)
    status = np.full(n,'pending',dtype='<U24')
    status[rows<2] = 'insufficient_views'
    status[(rows>=2)&(good!=use).any(1)] = 'inverse_distortion'
    minimum = np.full(n,np.nan)
    maximum = np.full(n,np.nan)
    baseline = np.zeros(n)
    for a,b in combinations(range(len(t)), 2):
        valid = good[:,a]&good[:,b]
        v = direction[valid,a]
        w = direction[valid,b]
        # 视线取锐夹角，近平行及近反平行均为病态。
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(v,w),axis=1),abs((v*w).sum(1))))
        minimum[valid] = np.fmin(minimum[valid],angle)
        maximum[valid] = np.fmax(maximum[valid],angle)
        baseline[valid] = np.maximum(baseline[valid],np.linalg.norm(centers[a]-centers[b]))
    status[(status=='pending')&(baseline==0)] = 'coincident_centers'
    D = np.eye(3)-direction[...,None]*direction[...,None,:]
    D = np.where(good[...,None,None],D,0.)
    rhs = np.einsum('ncij,cj->nci',D,centers)
    xyz,rank,ray_condition = _least_squares(D.reshape(n,3*len(t),3),rhs.reshape(n,3*len(t)),3*rows)
    status[(status=='pending')&(rank<3)] = 'ray_rank_deficient'
    cond,steps = _refine(xyz,uv,use,t,p,status)
    xyz[status!='ok'] = np.nan
    pred,depth = _project(xyz,t,p)
    error = np.linalg.norm(pred-uv,axis=-1)
    if not np.array_equal(np.isfinite(error),use&(status=='ok')[:,None]):
        raise ArithmeticError('重投影状态与有效观测不符')
    return dict(xyz=xyz,error_px=error,depth=depth,status=status,views=rows,
                min_angle_deg=minimum,max_angle_deg=maximum,ray_rank=rank,
                ray_condition=ray_condition,pixel_condition=cond,iterations=steps)


def triangulate(uv,T,P):
    """单点或多点像素 (...,C,2) 交会。未解及不可比较项不生成数值。"""
    return _triangulate(uv,*_calibration(T,P))


def _triangulate(uv,t,p):
    data = _check_array(uv,(2,),'像点')
    if data.shape[-2:] != (len(t),2) or data.size==0:
        raise ValueError('输入必须包含与相机数相符的非空观测网格')
    flat = data.reshape(-1,len(t),2)
    chunks = [_triangulate_batch(flat[i:i+2048],t,p) for i in range(0,len(flat),2048)]
    return {key:np.concatenate([v[key] for v in chunks]).reshape(data.shape[:-2]+a.shape[1:])
            for key,a in chunks[0].items()}


def _fixed_camera_drop(measurements,t,p):
    # 对应已给定，只能检验几何一致性。严格的留机验证必须独立重跑检测与身份求解。
    flat = measurements.reshape(-1,len(t),2)
    known = np.isfinite(flat[...,0])
    eligible = known & (known.sum(1,keepdims=True)>=3)
    predicted = np.full_like(flat,np.nan)
    status = np.where(known,'insufficient_views','no_measurement').astype('<U24')
    for c in range(len(t)):
        idx = np.flatnonzero(eligible[:,c])
        if not len(idx):
            continue
        sub = flat[idx].copy()
        sub[:,c] = np.nan
        fit = _triangulate(sub,t,p)
        uv,depth = _project(fit['xyz'],t,p)
        state = fit['status'].copy()
        state[(state=='ok')&(depth[:,c]<=0)] = 'behind_held_camera'
        status[idx,c] = state
        predicted[idx,c] = uv[:,c]
    if not np.array_equal(status=='ok',np.isfinite(predicted[...,0])):
        raise ArithmeticError('留机预测与状态不符')
    shape = measurements.shape[:-1]
    return dict(predicted=predicted.reshape(measurements.shape),eligible=eligible.reshape(shape),
                error_px=np.linalg.norm(predicted-flat,axis=-1).reshape(shape),status=status.reshape(shape))


def _spread(x):
    if len(x)<2:
        return 0
    return int(np.linalg.matrix_rank(x-x.mean(0)))


def _pose_checks(obs,body,pose,t,p,direct):
    n = len(obs)
    measured = np.isfinite(obs[...,0])
    defined = np.isfinite(body[:,0])
    emitted = np.isfinite(pose[:,0,0])
    errors = np.full(obs.shape[:-1],np.nan)
    rank = np.full(n,-1,int)
    condition = np.full(n,np.nan)
    body_rank = np.zeros(n,int)
    direct_rank = np.zeros(n,int)
    status = np.full(n,'missing_pose',dtype='<U24')
    negative = np.zeros(n,int)
    for i in range(n):
        present = measured[i].any(0)
        recovered = direct['status'][i]=='ok'
        direct_rank[i] = _spread(direct['xyz'][i,recovered])
        indices = np.flatnonzero(present & defined)
        ref = body[indices]
        body_rank[i] = _spread(ref)
        if not emitted[i]:
            continue
        if not len(ref):
            status[i] = 'no_reference'
            continue
        R = pose[i,:,:3]
        world = ref @ R.T + pose[i,:,3]
        projected,z,jac = _project(world,t,p,True)
        target = obs[i][:,indices].transpose(1,0,2)
        visible = np.isfinite(target[...,0])
        negative[i] = int((visible & (z<=0)).sum())
        diff = np.linalg.norm(projected-target,axis=-1)
        errors[i][:,indices] = diff.T
        if not defined[present].all():
            status[i] = 'incomplete_template'
        elif len(ref)<3:
            status[i] = 'insufficient_identities'
        elif body_rank[i]<2:
            status[i] = 'collinear_body'
        elif negative[i]:
            status[i] = 'behind_camera'
        else:
            # 绕当前观测到的结构中心作局部旋转，平移按结构均方根半径无量纲化。
            rel = (ref-ref.mean(0)) @ R.T
            unit = np.sqrt(np.mean(np.sum(rel*rel,axis=1)))
            rotation = np.cross(np.eye(3)[None,:,:],rel[:,None,:]).transpose(0,2,1)
            J = np.concatenate((jac @ rotation[:,None],unit*jac),axis=-1)[visible].reshape(-1,6)
            s = np.linalg.svd(J,compute_uv=False)
            rank[i] = _rank(s,len(J))
            condition[i] = s[0]/s[-1] if rank[i]==6 else np.inf
            status[i] = 'locally_observable' if rank[i]==6 else 'pose_rank_deficient'
    return dict(status=status,emitted=emitted,body_rank=body_rank,direct_rank=direct_rank,
                rank=rank,condition=condition,negative_depths=negative,error_px=errors)


def _distances(direct,body,reference):
    if reference is not None:
        reference = np.asarray(reference,dtype=float)
        if reference.shape!=(len(body),len(body)) or np.isinf(reference).any():
            raise ValueError('距离参考应为 M×M 对称数组')
        if not np.allclose(reference,reference.T,rtol=_TOL,atol=0.,equal_nan=True) or (reference<0).any():
            raise ValueError('参考距离负数或不对称')
    pieces = []
    for i,xyz in enumerate(direct['xyz']):
        ids = np.flatnonzero(direct['views'][i]>=2)
        a,b = np.triu_indices(len(ids),1)
        a,b = ids[a],ids[b]
        d = np.linalg.norm(xyz[a]-xyz[b],axis=1)
        base = np.linalg.norm(body[a]-body[b],axis=1) if reference is None else reference[a,b]
        pieces.append((np.full(len(a),i),a,b,d,base))
    index,a,b,dist,rest = (np.concatenate(terms) for terms in zip(*pieces))
    relative = np.divide(abs(dist-rest),rest,out=np.full_like(dist,np.nan),where=rest>0)
    return dict(frame_index=index,identity_a=a,identity_b=b,distance=dist,
                reference=rest,absolute_error=abs(dist-rest),relative_error=relative)


def distribution(values, *, pixels=False):
    """仅有限解计算误差分布。保留应测数、所有失败项、两种分母，没有分母时返回空值。"""
    values = np.asarray(values,dtype=float).ravel()
    if np.any(values<0) or np.isinf(values).any():
        raise ValueError('误差应为非负有限数或 NaN')
    usable = values[np.isfinite(values)]
    n,m = len(values),len(usable)
    summary = dict(expected=n,solved=m,missing=n-m,median=None,p95=None,maximum=None,rmse=None)
    if m:
        summary.update(median=float(np.median(usable)),p95=float(np.percentile(usable,95)),
                       maximum=float(usable.max()),rmse=float(np.sqrt(np.mean(usable*usable))))
    if pixels:
        ok = int((usable<=1.).sum())
        summary.update(within_one=ok,over_one=m-ok,within_one_of_expected=ok/n if n else None,
                       within_one_of_solved=ok/m if m else None)
    return summary


def _counts(states):
    names,counts = np.unique(states,return_counts=True)
    return {str(name):int(count) for name,count in zip(names,counts,strict=True)}


def _summarize(mask,obs,direct,held,poses,dist):
    measured = np.isfinite(obs[mask,...,0])
    cameras = measured.any(2).sum(1)
    multi = direct['views'][mask]>=2
    projected = multi[:,None] & measured
    held_valid = held['eligible'][mask]
    body_seen = poses['emitted'][mask,None,None] & measured
    pair_indices = mask[dist['frame_index']]
    def per_camera(error,eligible):
        selected = error[mask]
        return dict(total=distribution(selected[eligible],pixels=True),
                    cameras=[distribution(selected[:,c][eligible[:,c]],pixels=True) for c in range(obs.shape[1])])
    return dict(groups=int(mask.sum()),observations=int(measured.sum()),without_points=int((cameras==0).sum()),
                cameras_per_group=np.bincount(cameras,minlength=obs.shape[1]+1).tolist(),
                multi_view_targets=int(multi.sum()),direct_states=_counts(direct['status'][mask][multi]),
                direct_frames_noncollinear=int((direct['rank_3d'][mask]>=2).sum()),
                emitted_poses=int(poses['emitted'][mask].sum()),pose_states=_counts(poses['status'][mask]),
                no_pose_observations=int(measured[~poses['emitted'][mask]].sum()),
                reprojection=per_camera(direct['error_px'].swapaxes(1,2),projected),
                fixed_identity_excluded_camera=per_camera(held['error_px'].swapaxes(1,2),held_valid.swapaxes(1,2)),
                held_states=_counts(held['status'][mask][held_valid]),
                pose_residual=per_camera(poses['error_px'],body_seen),
                pose_residual_all_observed=per_camera(poses['error_px'],measured),
                pair_length_error=distribution(dist['absolute_error'][pair_indices]),
                pair_relative_error=distribution(dist['relative_error'][pair_indices]))


def evaluate(T,P,obs,body,pose,frames,*,reference_distances=None):
    """固定对应几何复核。返回详细数组和可序列化的分段 summary，不决定身份真实性或全局唯一性。

    obs 为 (n,C,M,2)，body 为 (M,3)，pose 为 (n,3,4) 机体到世界。
    direct、held 按 (n,M,C) 存逐观测误差；poses 的误差按 (n,C,M) 排列。
    帧号按原始清单，不用数组行号替代。扭曲后的原始像素左上为 (0,0)。
    """
    t,p = _calibration(T,P)
    xy = _check_array(obs,(2,),'观测')
    model = _check_array(body,(3,),'结构')
    given = _check_array(pose,(3,4),'位姿')
    idx = np.asarray(frames)
    if idx.ndim!=1 or not len(idx) or idx.dtype.kind not in 'iu' or np.any(idx[1:]<=idx[:-1]):
        raise ValueError('需要严格递增的非空原始帧号')
    if np.any((idx<135)|(idx>870)):
        raise ValueError('原始帧号不在预注册区间')
    if model.ndim!=2 or not len(model) or xy.shape!=(len(idx),len(t),len(model),2) or given.shape!=(len(idx),3,4):
        raise ValueError('观测、位姿、机体点或帧号的维度不匹配')
    _check_rotation(np.asarray(pose)[np.isfinite(given[:,0,0]),:,:3])
    for i,cam in np.argwhere(np.isfinite(xy[...,0]).sum(2)>1):
        pair = xy[i,cam]
        pair = pair[np.isfinite(pair[:,0])]
        if len(np.unique(pair,axis=0)) != len(pair):
            raise ValueError(f'第 {idx[i]} 帧相机 {cam} 同一像素中心分配给多个身份')
    measurements = xy.swapaxes(1,2)
    direct = _triangulate(measurements,t,p)
    held = _fixed_camera_drop(measurements,t,p)
    poses = _pose_checks(xy,model,given,t,p,direct)
    direct['rank_3d'] = poses['direct_rank']
    dist = _distances(direct,model,reference_distances)
    hold = ((idx-135)//16)%5 == 2
    sections = dict(all=np.ones(len(idx),bool),development=~hold,holdout=hold)
    summary = {name:_summarize(mask,xy,direct,held,poses,dist) for name,mask in sections.items()}
    summary['scope'] = ('固定物理身份下的几何一致性。每次去掉一台相机重新交会后回投，未独立重做原始身份关联。'
                        '局部满秩不能证明全局唯一。误差按所有应测项计覆盖，分布取有限解。')
    return dict(frames=idx,summary=summary,direct=direct,held=held,poses=poses,distances=dist)
