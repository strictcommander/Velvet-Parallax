"""保持所有实测原始像素，联合优化相机内的时间对应和离散身份。"""
from time import perf_counter
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from rigid_bundle import RigidBundle, loss2, transform
from calib_optics import project
from black_data import holdout, blocks
from black_replay import diagnostics
from black_group import check


def edges(ids, frames, chain):
    """仅在已独立确认的原始暗峰链接两端都有观测时施加条件似然。"""
    f,c,k = np.where(ids >= 0)
    raw = ids[f,c,k]
    order = np.argsort(raw)
    by_raw = raw[order]
    if not len(by_raw):
        return np.empty(0,int),np.empty(0,int),np.empty(0,float)
    if np.any(np.diff(by_raw) <= 0):
        raise ValueError('原始暗峰重复使用')
    use = np.asarray(chain['reliable'],bool)
    a,b = [np.asarray(chain[key][use],int) for key in ('raw_a','raw_b')]
    left,right = [order[np.minimum(np.searchsorted(by_raw, r), len(order)-1)] for r in (a,b)]
    eligible = (raw[left] == a) & (raw[right] == b)
    i,j = left[eligible],right[eligible]
    if not (np.array_equal(c[i],c[j]) and np.all(frames[f[j]]-frames[f[i]] == 1)
            and np.all(holdout(frames[f[i]]) == holdout(frames[f[j]]))
            and len(np.unique(i)) == len(i) and len(np.unique(j)) == len(j)):
        raise ValueError('匿名链接跨机位、跨时段或不是一一对应')
    lr = chain['appearance_loglr'][use][eligible]
    if not np.isfinite(lr).all():
        raise ValueError('外观似然不完整')
    # 对相邻暗峰的同源与独立模型给相同先验，连接可断开。不同身份只能由独立模型解释。
    return i,j,2.*np.logaddexp(0.,lr)


def options(result, sparse, radius, side_radius, scale):
    """空间规则沿用初次匹配的几何门限。只改变指派，不删原始观测，不按后验残差截尾。"""
    ids = result['ids']
    f,c,k = np.where(ids >= 0)
    seq = f*ids.shape[1]+c
    poses,body,T,P = [result[x] for x in ('pose','body','T','P')]
    uv = project(transform(poses,body),T,P)[0].swapaxes(1,2)
    local = np.char.startswith(result['route'],'共视三点')
    all_labels = np.arange(len(body))
    groups = []
    starts = np.r_[0,1+np.where(np.diff(seq))[0],len(k)]
    for l,r in zip(starts[:-1],starts[1:]):
        t,cam = f[l],c[l]
        labels,limit = (sparse,side_radius) if local[t] else (all_labels,radius)
        z = result['obs'][t,cam,k[l:r]]
        d2 = cdist(z,uv[t,cam,labels],metric='sqeuclidean')
        i,j = np.nonzero(d2 < limit**2)
        groups.append((l+i,labels[j],loss2(d2[i,j],scale)[0]))
    row,label,cost = [np.concatenate(part) for part in zip(*groups)]
    if not np.array_equal(row[k[row]==label],np.arange(len(f))):
        raise ArithmeticError('原始测量不在解算时定义的几何候选集内')
    return seq,k,row,label,cost


def optimize_identities(seq, before, row, label, cost, i, j, penalty, count):
    """原始峰恰用一次，每个身份每机每帧至多一次。最大化共享身份的跨时刻边证据。"""
    slot = seq[row]*count+label
    degrees = np.bincount(row,minlength=len(seq))
    if (degrees < 1).any():
        raise ValueError('有测量缺少候选身份')
    active = degrees > 1
    ix = np.flatnonzero(active[row])
    if not len(ix):
        return before.copy(),dict(variables=0, pairs=0)
    u,l = row[ix],label[ix]
    rows,ri = np.unique(u,return_inverse=True)
    slots,si = np.unique(slot[ix],return_inverse=True)
    blocked = np.isin(slots,slot[~active[row]])
    fees = cost[ix].copy()
    choices = {int(q):{} for q in rows}
    for x,(q,v) in enumerate(zip(u,l)):
        choices[q][int(v)] = x
    left,right,price = [],[],[]
    for e in np.flatnonzero(active[i] | active[j]):
        p,q = i[e],j[e]
        if active[p] and active[q]:
            a,b = choices[p],choices[q]
            for v in sorted(a.keys() & b.keys()):
                left.append(a[v]); right.append(b[v]); price.append(penalty[e])
        else:
            if active[q]:
                p,q = q,p
            link = choices[p].get(int(before[q]))
            if link is not None:
                fees[link] -= penalty[e]
    # 辅助量上界为两端二元选项的较小者，负目标系数令其等于逻辑与。
    n,m,a,b = len(ix),len(price),len(rows),len(slots)
    x,y = np.arange(n),np.arange(m)
    r = np.r_[ri,a+si,a+b+y,a+b+y,a+b+m+y,a+b+m+y]
    c = np.r_[x,x,n+y,np.asarray(left,int),n+y,np.asarray(right,int)]
    values = np.r_[np.ones(2*n),np.ones(m),-np.ones(m),np.ones(m),-np.ones(m)]
    matrix = coo_matrix((values,(r,c)),shape=(a+b+2*m,n+m)).tocsc()
    lo = np.r_[np.ones(a),np.full(b+2*m,-np.inf)]
    hi = np.r_[np.ones(a),(~blocked).astype(float),np.zeros(2*m)]
    result = milp(np.r_[fees,-np.asarray(price)],integrality=np.r_[np.ones(n),np.zeros(m)],
                  bounds=Bounds(0.,1.),constraints=LinearConstraint(matrix,lo,hi),
                  options={'mip_rel_gap':0.})
    if not result.success:
        raise ArithmeticError(result.message)
    take = result.x[:n] > .5
    if len(np.unique(u[take])) != a or int(take.sum()) != a:
        raise ArithmeticError('离散身份选择不完整')
    after = before.copy()
    after[u[take]] = l[take]
    if len(np.unique(seq*count+after)) != len(after):
        raise ArithmeticError('身份冲突')
    return after,dict(variables=n, pairs=m, ambiguous_measurements=a)


def _one(result, chain, sparse, radius, side_radius, scale):
    start = perf_counter()
    ids = result['ids']
    f,c,k = np.where(ids >= 0)
    i,j,penalty = edges(ids,result['frames'],chain)
    if not len(i):
        return result,dict(links=0,changed=0,elapsed_s=perf_counter()-start)
    seq,before,row,label,cost = options(result,sparse,radius,side_radius,scale)
    after,trace = optimize_identities(seq,before,row,label,cost,i,j,penalty,len(result['body']))
    def energy(identity):
        mask = identity[row] == label
        switched = identity[i] != identity[j]
        return float(cost[mask].sum()+penalty[switched].sum()),int(switched.sum())
    old,old_swaps = energy(before)
    new,new_swaps = energy(after)
    if new > old+1.e-9*max(1.,old):
        raise ArithmeticError('联合目标未下降')
    changed = before != after
    info = dict(**trace,links=len(i),changed=int(changed.sum()),cost_before=old,cost_after=new,
                switches_before=old_swaps,switches_after=new_swaps,
                altered_raw=ids[f[changed],c[changed],k[changed]],
                old_label=before[changed],new_label=after[changed])
    output = dict(result)
    output['ids'] = np.full_like(ids,-1)
    output['obs'] = np.full_like(result['obs'],np.nan)
    output['ids'][f,c,after] = ids[f,c,k]
    output['obs'][f,c,after] = result['obs'][f,c,k]
    output['ambiguous'] = result['ambiguous'].copy()
    output['ambiguous'][f[changed],c[changed],after[changed]] = True
    output['ambiguous'][f[changed],c[changed],before[changed]] = True
    output['pose'] = result['pose'].copy()
    touched = np.unique(f[changed])
    if len(touched):
        rb = RigidBundle(result['T'],result['P'],output['obs'][touched],scale=scale)
        _,pose,details = rb.solve(result['body'],output['pose'][touched],max_iter=60)
        if details['status'] not in ('相对代价收敛','数值精度'):
            raise ArithmeticError(details['status'])
        output['pose'][touched] = pose
        info['pose_cost'] = details['cost']
        # 测量数和漏检项不变，按重新指派后的几何残差更新初始评分。
        def objective(v):
            e = diagnostics(v)
            return np.sum(loss2(np.where(v['ids']>=0, e**2, 0.),scale)[0],axis=(1,2))
        output['score'] = result['score'] + objective(output) - objective(result)
    info['reestimated'] = len(touched)
    np.testing.assert_array_equal(np.sort(output['ids'],axis=2),np.sort(ids,axis=2))
    info['elapsed_s'] = perf_counter()-start
    return output,info


def associate(pool, result, chain, sparse, *, radius=8., side_radius=6., scale=1.):
    """每段独立构造整数问题和连续重解。留出时刻不与开发段共享求解器或收敛判断。"""
    start = perf_counter()
    check(pool,result)
    keys = ('body','T','P','cameras','wall_seconds')
    output = dict(result)
    changed_fields = ('ids','obs','ambiguous','pose','score')
    for key in changed_fields:
        output[key] = np.empty_like(result[key])
    frames = result['frames']
    details = []
    if (not np.isin(chain['frame_a'],frames).all() or not np.isin(chain['frame_b'],frames).all()
            or not np.all(chain['frame_a']+1 == chain['frame_b'])
            or np.any(holdout(chain['frame_a']) != holdout(chain['frame_b']))):
        raise ValueError('时间证据与求解时段不一致')
    for group in blocks(frames):
        l = np.searchsorted(frames,group[0])
        part = slice(l,l+len(group))
        r = {k:v if k in keys else v[part] for k,v in result.items()}
        allowed = (chain['frame_a']>=group[0]) & (chain['frame_b']<=group[-1])
        links = {k:chain[k][allowed] for k in ('raw_a','raw_b','reliable','appearance_loglr')}
        fixed, info = _one(r,links,sparse,radius,side_radius,scale)
        details.append(dict(first=group[0],last=group[-1],holdout=holdout(group[0]),**info))
        for key in changed_fields:
            output[key][part] = fixed[key]
    check(pool,output)
    total = {key:sum(r.get(key,0) for r in details) for key in
             ('links','changed','switches_before','switches_after','reestimated','variables')}
    return output,dict(**total,segments=details,elapsed_s=perf_counter()-start)
