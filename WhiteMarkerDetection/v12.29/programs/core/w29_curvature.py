"""固定已认出的对应关系，计算第二轮标定和留机交会的局部隐式导数。

只增补后验字段。稳健损失尺度、像点精度及分段归属都固定。旋转在终态
左乘指数图中求导，光心在世界系中平移。令一个开发段的权重从 1 变成
1-t，full_action 和 full_shifts 分别是 t=0 时的参数与像素导数。
"""
import numpy as np
from camera_geometry import skew, sum_rows


def _check(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def _t(x):
    return x.swapaxes(-1, -2)


def _outer(a, b):
    return a[..., :, None] * b[..., None, :]


def _mv(a, b):
    return (a @ b[..., None])[..., 0]


def _selector(info, cameras):
    # 每机依次为旋转三轴、光心三轴、等焦距、主点以及四个畸变项。
    lens = (0, 2, 3, 4, 5, 6, 7)
    kinds = tuple([('rotation', i) for i in range(3)] +
                  [('center', i) for i in range(3)] + [('lens', i) for i in lens])
    cols = list(zip(info['parameter_camera'], info['parameter_kind'],
                    info['parameter_component'], strict=True))
    mat = np.zeros((cameras, len(kinds), len(cols)))
    for j, (c, key, component) in enumerate(cols):
        _check(0 <= c < cameras and (key, component) in kinds, '相机列超出模型')
        mat[c, kinds.index((key, component)), j] = 1.
    count = mat.sum(axis=2)
    _check(np.all(count[:, :3] == 1) and np.all(count[:, 6:] == 1) and
           np.all(count <= 1) and np.all(count[:, 3:6] == count[:, 3:4]), '相机列缺失或重复')
    return mat


def _curvature(v, R, P, beta, whole):
    """返回像素投影与原像素余量梯度 beta 的内积对各参数的二阶项。

    这里只计算残差引起的曲率。调用方另加一阶投影导数与损失曲率的乘积。
    每行的物点坐标、相机、镜头均在同一个线性化位置。
    """
    z = v[:, 2:3]
    _check(np.all(z > 0) and np.all(P[:, 0] == P[:, 1]) and np.all(P[:, 0] > 0),
           '投影要求正深度与正的等焦距')
    x = v[:, :2] / z
    r = (x*x).sum(axis=1, keepdims=True)
    f = P[:, :1]
    k1, k2, k3 = (P[:, j:j+1] for j in (4, 5, 8))
    p = P[:, [7, 6]]
    a = beta*f
    ax = (a*x).sum(axis=1, keepdims=True)
    ap = (a*p).sum(axis=1, keepdims=True)
    radial = 1 + r*(k1 + r*(k2+r*k3))
    dr = k1+r*(2*k2+3*k3*r)
    ddr = 2*k2+6*k3*r
    # 标量项为 (a·x)(radial+2p·x)+(a·p)r，主点仅有线性项。
    h = ax*dr + ap
    gx = a*(radial+2*(p*x).sum(axis=1, keepdims=True)) + 2*(x*h+p*ax)
    temp = 2*_outer(a, dr*x+p)
    qxx = temp + _t(temp) + (2*h)[..., None]*np.eye(2) + (4*ax*ddr)[..., None]*_outer(x, x)
    norm = np.empty((len(x), 2, 3))
    norm[:, :, :2] = np.eye(2)
    norm[:, :, 2] = -x
    norm /= z[..., None]
    g = _mv(_t(norm), gx)
    q = _t(norm) @ qxx @ norm
    q[:, :, 2] -= g/z
    q[:, 2, :] -= g/z
    # 归一化坐标对镜头列的混合项。镜头第 3、4 个畸变参数的次序是 y、x。
    mix = np.zeros((len(x), 2, 7))
    mix[:, :, 0] = gx/f
    mix[:, :, 3] = r*a+2*ax*x
    mix[:, :, 4] = r*r*a+4*r*ax*x
    mix[:, :, 5:] = (2*(_outer(a, x)+_outer(x, a)+ax[..., None]*np.eye(2)))[:, :, ::-1]
    qk = _t(norm) @ mix
    A = -skew(v)
    xx = _t(R) @ q @ R
    wx = (_t(A) @ q - skew(g)) @ R
    xk = _t(R) @ qk
    xc = np.concatenate((_t(wx), -xx, xk), axis=2)
    if not whole:
        return xx, xc

    # 指数映射二阶项的极化形式。焦距乘畸变项同样有非零混合二阶导数。
    rv = _outer(g, v)
    ww = _t(A) @ q @ A + .5*(rv+_t(rv)) - (g*v).sum(1)[:, None, None]*np.eye(3)
    wk = _t(A) @ qk
    kk = np.zeros((len(v), 7, 7))
    fk = np.concatenate((ax*r, ax*r*r, (2*ax*x+r*a)[:, ::-1]), axis=1) / f
    kk[:, 0, 3:] = fk
    kk[:, 3:, 0] = fk
    cc = np.concatenate((np.concatenate((ww, -wx, wk), axis=2), -xc,
                         np.concatenate((_t(wk), -_t(xk), kk), axis=2)), axis=1)
    return xx, xc, cc


def _positive(H, label):
    eig = np.linalg.eigvalsh(H)
    _check(np.isfinite(eig).all() and np.all(eig[..., 0] > 0.) and
           np.all(np.linalg.matrix_rank(H) == H.shape[-1]), label)
    return eig


def _symmetric(x):
    return .5*(x+_t(x))


def curvature_calibration(second, result):
    """在 w28_blocks.compute 末尾调用，传二轮方向标定对象及原始 result 字典。"""
    from w28_blocks import _roundoff
    state = tuple(result['state_'+k] for k in ('R', 'C', 'P', 'X'))
    R, C, P, X = (np.asarray(z, dtype=np.float64) for z in state)
    L = _selector(result, len(C))
    c, i = result['camera_index'], result['group_index']
    _check(np.array_equal(i, second.i) and np.array_equal(c, second.c) and
           np.array_equal(result['upper'], second.L) and second.delta == result['scale_px'],
           '原二轮标定与分段记录不一致')
    e, G, J = second.evaluate(state, True)
    w = result['weight']
    _check(np.array_equal(e, result['residual']), '二轮残差不符')
    W = w[:, None, None]*np.eye(2) - w[:, None, None]**3*_outer(e, e)
    grad = e*w[:, None]
    # beta 处于原图坐标系。方向矩阵已经进入 J、G，不能重复施加。
    beta = _mv(_t(second.L), grad)
    v = _mv(R[c], X[i]-C[c])
    xx, xc, cc = _curvature(v, R[c], P[c], beta, True)
    n, width = len(X), G.shape[2]
    A = _symmetric(sum_rows(_t(J) @ W @ J + xx, i, n))
    U = sum_rows(_t(J) @ W @ G + xc @ L[c], i, n)
    H = G.reshape(-1, width).T @ (W @ G).reshape(-1, width)
    for camera, mat in enumerate(L):
        H += mat.T @ cc[c == camera].sum(axis=0) @ mat
    eig = _positive(A, '物点完整曲率不正定或不满秩')
    B = U.reshape(-1, width).T
    S = _symmetric(H - B @ np.linalg.solve(A, U).reshape(-1, width))
    _check(np.isfinite(S).all() and np.all(np.diag(S) > 0), '完整相机消元矩阵无效')
    d = np.sqrt(np.diag(S))
    scaled = S/d[:, None]/d
    values = _positive(scaled, '相机完整曲率不正定或不满秩')
    raw = sum_rows(_mv(_t(G), grad), i, n)
    b = result['local_gradient']
    gain = np.linalg.solve(A, b[..., None])[..., 0]
    group_score = raw - _mv(_t(U), gain)
    profile = result['raw_gradient'] - B @ gain.ravel()
    anchor = int(result['anchor_groups'])
    block = result['block_index']
    train = result['training_index']
    slot = np.searchsorted(block, train//16)
    _check(not result['held'][train].any() and np.array_equal(block[slot], train//16)
           and len(slot) == n-anchor, '训练块与留出不相容')
    score = np.zeros((len(block), width))
    np.add.at(score, slot, group_score[anchor:])
    anchor_score = group_score[:anchor].sum(axis=0)
    raw_mag = np.abs(G.reshape(-1, width)).T @ np.abs(grad.ravel())
    _roundoff(anchor_score+score.sum(axis=0), profile, raw_mag+np.abs(B) @ np.abs(gain.ravel()),
              2*len(i)+4*n+len(block)+12, '完整曲率分块梯度不符')
    action = np.linalg.solve(scaled, (score/d).T).T/d
    mag = np.abs(S) @ np.abs(action.T)+np.abs(score.T)
    error, limit = _roundoff(S @ action.T, score.T, mag, 4*width+8, '完整曲率回代不符')
    _check(np.all(action[result['block_groups'] == 0] == 0), '空块有非零方向')
    extra = dict(S=S, diagonal_scale=d, condition=np.linalg.cond(scaled),
                 condition_raw=np.linalg.cond(S), action=action, group_score=group_score,
                 score=score, anchor_score=anchor_score, profile_gradient=profile,
                 solve_error=error.T, solve_limit=limit.T,
                 point_min_eigen=eig[:, 0], scaled_min_eigen=values[0])
    _check(all(np.isfinite(x).all() for x in extra.values()), '完整曲率含非有限值')
    return {'full_'+name: np.asarray(v, dtype=np.float64) for name, v in extra.items()}


def _predict(X, src, target, obs, M, T, P, info, L):
    from w28_response import derivatives
    n, k = src.shape
    _check(k in (2, 3) and np.all((src >= 0) & (src < len(T))) and np.all(src != target[:, None])
           and np.all(np.diff(np.sort(src, axis=1), axis=1) > 0), '来源包含目标、重复或越界机位')
    _check(np.array_equal(M, _t(M)) and np.isfinite(obs).all() and np.isfinite(M).all() and
           np.all(np.linalg.eigvalsh(M) > 0), '无效来源像素或精度')
    x = np.repeat(X, k, axis=0)
    c = src.ravel()
    pix, J, G = derivatives(x, c, T, P, info)
    _, D, B = derivatives(X, target, T, P, info)
    W = M.reshape(-1, 2, 2)
    beta = _mv(W, pix-obs.reshape(-1, 2))
    R = T[c, :, :3]
    v = _mv(R, x) + T[c, :, 3]
    xx, xc = _curvature(v, R, P[c], beta, False)
    H = _symmetric((_t(J) @ W @ J + xx).reshape(n, k, 3, 3).sum(axis=1))
    _positive(H, '交会完整曲率不正定或不满秩')
    Hxc = (_t(J) @ W @ G + xc @ L[c]).reshape(n, k, 3, -1).sum(axis=1)
    jac = _t(np.linalg.solve(H, _t(D)))
    local = jac[:, None] @ (_t(J) @ W).reshape(n, k, 3, 2)
    # 包含残差二阶导数时，协方差不能简写成目标导数乘逆曲率。
    cov = _symmetric((local @ np.linalg.solve(M, _t(local))).sum(axis=1))
    direct = B - jac @ Hxc
    shifts = direct @ info['full_action'].T
    original = direct @ info['action'].T
    blocks = _symmetric(shifts @ _t(shifts))
    _check(np.all(np.linalg.eigvalsh(cov) > 0), '来源响应的协方差不正定')
    return dict(local=local, shifts=shifts, intersection_shifts=original,
                source_cov=cov, block_cov=blocks, condition=np.linalg.cond(H))


def curvature_response(out, T, P, rows, a):
    """在 w28_response.record 已完成原列后调用。只按已核实的来源索引取像点。"""
    with np.load(out/'标定分段.npz', allow_pickle=False) as fp:
        names = ('block_index', 'parameter_camera', 'parameter_kind', 'parameter_component',
                 'action', 'full_action', 'state_R', 'state_C', 'state_P')
        info = {name: fp[name] for name in names}
    _check(np.array_equal(info['block_index'], a['block_index']) and
           np.array_equal(info['state_R'], T[:, :, :3]) and np.array_equal(info['state_P'], P),
           '镜头或开发块不属于本轮')
    shift = T[:, :, 3] + _mv(T[:, :, :3], info['state_C'])
    bound = _mv(np.abs(T[:, :, :3]), np.abs(info['state_C'])) + np.abs(T[:, :, 3])
    _check(np.all(np.abs(shift) <= 8*np.finfo(float).eps*bound), '本轮世界光心与交会不符')
    L = _selector(info, len(T))
    fields = ('local', 'shifts', 'source_cov', 'block_cov', 'condition', 'intersection_shifts')
    extra = {k: np.full_like(a['shifts' if k == 'intersection_shifts' else k], np.nan,
                             dtype=np.float64) for k in fields}
    count = (a['rows'] >= 0).sum(axis=1)
    _check(np.all((count == 2) | (count == 3)), '来源行数错误')
    for k in (2, 3):
        active = np.flatnonzero((count == k) & a['valid'])
        for start in range(0, len(active), 512):
            q = active[start:start+512]
            target = a['target'][q]
            ids = a['rows'][q, :k]
            src = a['cameras'][q, :k]
            _check(np.all(ids >= 0) and np.all(src != target[:, None]) and
                   np.all((target >= 0) & (target < len(T))), '来源行越界或混入目标机')
            entries = [[rows[i] for i in line] for line in ids]
            for r, line in enumerate(entries):
                for j, item in enumerate(line):
                    if (item['row'] != ids[r, j] or item['camera'] != src[r, j] or
                            item['frame'] != a['frame'][q[r]]):
                        raise ValueError('来源行与本帧机位未对齐')
            obs = np.asarray([[s['point'] for s in group] for group in entries], float)
            M = np.asarray([[s['precision'] for s in group] for group in entries], float)
            values = _predict(a['xyz'][q], src, target, obs, M, T, P, info, L)
            for name, value in values.items():
                if name == 'local':
                    extra[name][q, :k] = value
                else:
                    extra[name][q] = value
    for key, value in extra.items():
        previous = a['shifts' if key == 'intersection_shifts' else key]
        _check(np.array_equal(np.isfinite(value), np.isfinite(previous)) and not np.isinf(value).any(),
               '完整导数与原始有效组不符')
    return {'full_'+key: value for key, value in extra.items()}
