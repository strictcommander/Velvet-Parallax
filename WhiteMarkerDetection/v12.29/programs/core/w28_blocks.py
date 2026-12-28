"""仅用第二轮联合标定的开发观测，计算分块减权时的相机参数一阶变化。"""
import numpy as np


def _check(ok, message):
    if not ok:
        raise ArithmeticError(message)


def _labels(second, cameras):
    # 与 Optic.move 的列顺序一致。旋转左乘，光心在世界系中平移，镜头列 0 同时改变两个焦距。
    turned = tuple(int(c) for c in second.translation)
    cols = tuple(int(c) for c in second.cols)
    _check(len(set(turned)) == len(turned) and all(0 <= c < cameras for c in turned), "光心自由度错误")
    _check(cols == (0, 2, 3, 4, 5, 6, 7) and second.j == len(cols), "镜头自由度与标定模型不符")
    keys = [(c, "rotation", j) for c in range(cameras) for j in range(3)]
    keys += [(c, "center", j) for c in turned for j in range(3)]
    _check(len(keys) == second.nlens, "外参索引错位")
    keys += [(c, "lens", j) for c in range(cameras) for j in cols]
    _check(len(keys) == second.width and len(keys) == len(set(keys)), "相机参数索引不唯一")
    camera, kind, component = zip(*keys)
    return dict(parameter_camera=np.asarray(camera, dtype=np.int64), parameter_kind=np.asarray(kind),
                parameter_component=np.asarray(component, dtype=np.int64),
                turned=np.asarray(turned, dtype=np.int64), lens_columns=np.asarray(cols, dtype=np.int64))


def _cluster(score, count, slot, anchors):
    rows = np.zeros((count, score.shape[1]))
    np.add.at(rows, slot, score[anchors:])
    return rows, score[:anchors].sum(axis=0)


def _roundoff(x, y, magnitude, terms, label):
    # 以未抵消前的绝对量确定归并误差界，避免用近零的终点梯度本身作分母。
    factor = terms * np.finfo(np.float64).eps
    _check(0 < factor < 1, "浮点误差界失效")
    limit = factor / (1.0-factor) * magnitude
    error = np.abs(x-y)
    _check(np.isfinite(limit).all() and np.all(error <= limit), label)
    return error, limit


def compute(second, state, training_index, frame_count, held):
    """在 second.solve 返回后立即调用。action 每行对应一个开发块的单位减权方向。"""
    from camera_geometry import sum_rows

    ids, hold = np.asarray(training_index), np.asarray(held)
    _check(hold.dtype == np.bool_ and hold.shape == (frame_count,) and frame_count > 0, "留出掩码错误")
    block = np.arange(frame_count, dtype=np.int64)//16
    _check(np.array_equal(hold, hold[::16][block]), "开发和留出帧混入同一块")
    index = np.flatnonzero(~hold[::16])
    _check(index.size > 0 and ids.ndim == 1 and ids.dtype.kind in "iu" and ids.size > 0,
           "缺少开发块或训练组")
    _check(np.all((ids >= 0) & (ids < frame_count)) and np.all(ids[:-1] <= ids[1:]), "训练帧越界或乱序")
    _check(not hold[ids].any(), "留出帧参加了标定")
    slot = np.searchsorted(index, block[ids])
    _check(np.array_equal(index[slot], block[ids]), "训练组归属错误")
    n, p = second.n, second.width
    anchor = n-len(ids)
    _check(anchor > 0, "缺少锚点或训练行错位")
    R, C, P, X = (np.asarray(x) for x in state)
    cameras = len(C)
    _check(R.shape == (cameras,3,3) and C.shape == (cameras,3) and P.shape == (cameras,9)
           and X.shape == (n,3) and all(np.isfinite(x).all() for x in state), "二轮标定状态错误")
    labels = _labels(second, cameras)
    i, c = second.i, second.c
    _check(i.shape == c.shape == (len(second.obs),) and np.all((i >= 0) & (i < n))
           and np.all((c >= 0) & (c < cameras)) and np.all(np.diff(i*cameras+c) > 0),
           "标定观测顺序、组号或机位错误")
    upper = second.L
    _check(upper.shape == (len(i),2,2) and np.isfinite(upper).all() and np.all(upper[:,1,0] == 0)
           and np.all(np.diagonal(upper,axis1=1,axis2=2) > 0)
           and np.all(upper[i < anchor] == np.eye(2)), "第二轮方向权重错误")
    _check(np.isfinite(second.delta) and second.delta > 0, "稳健损失尺度无效")

    # 与 Optic.solve 终止步使用相同的方向左乘、稳健损失曲率、分组方式和无阻尼消元顺序。
    e, G, L = second.evaluate(state, True)
    cost, w = second.loss(e)
    _check(e.shape == (len(i),2) and G.shape == (len(i),2,p) and L.shape == (len(i),2,3)
           and np.isfinite(cost) and np.all(w > 0) and np.isfinite(w).all(), "残差或导数错误")
    W = w[:,None,None]*np.eye(2)-w[:,None,None]**3*e[:,:,None]*e[:,None,:]
    Ji = L.transpose(0,2,1)
    grad = e*w[:,None]
    A = sum_rows(Ji@W@L,i,n)
    U = sum_rows(Ji@W@G,i,n)
    b = sum_rows((Ji@grad[...,None])[...,0],i,n)
    H = G.reshape(-1,p).T@(W@G).reshape(-1,p)
    g = G.reshape(-1,p).T@grad.ravel()
    _check(np.linalg.matrix_rank(A).min() == 3, "物点交会退化")
    B = U.reshape(-1,p).T
    S = H-B@np.linalg.solve(A,U).reshape(-1,p)
    _check(np.isfinite(S).all() and np.all(np.diag(S) > 0), "相机消元矩阵无效")
    d = np.sqrt(np.diag(S))
    scaled = S/d[:,None]/d
    _check(np.linalg.matrix_rank(scaled) == p, "相机参数缺少独立约束")
    condition = np.linalg.cond(scaled)
    local = np.max(np.abs(b)/np.sqrt(np.diagonal(A,axis1=1,axis2=2)))
    gradient = max(local, np.max(np.abs(g)/np.sqrt(np.diag(H))))
    _check(gradient < 1.e-6 and np.isfinite(condition), "标定未达到原始停止条件")

    # 每个训练组的三维位置都是独立未知量。锚点也参与 S，单独记录其得分，不把它复制给各块。
    raw = sum_rows((G.transpose(0,2,1)@grad[...,None])[...,0],i,n)
    inv_b = np.linalg.solve(A,b[...,None])[...,0]
    group_score = raw-(U.transpose(0,2,1)@inv_b[...,None])[...,0]
    profile = g-B@inv_b.ravel()
    raw_score, anchor_raw = _cluster(raw, len(index), slot, anchor)
    score, anchor_score = _cluster(group_score, len(index), slot, anchor)
    recombined = raw_score.sum(axis=0)+anchor_raw
    reduced = score.sum(axis=0)+anchor_score
    # 归并次序不同。分别核对相机原梯度及消元后的梯度，完整保留未消去的位置梯度。
    mag = np.abs(G.reshape(-1,p)).T@np.abs(grad.ravel())
    terms = 2*len(i)+n+len(index)+8
    raw_error, raw_limit = _roundoff(recombined, g, mag, terms, "分块原梯度与终点不符")
    mag = mag+np.abs(B)@np.abs(inv_b.ravel())
    score_error, score_limit = _roundoff(reduced, profile, mag, terms+3*n+4, "分块消元得分与终点不符")
    joined_gradient = max(local, np.max(np.abs(recombined)/np.sqrt(np.diag(H))))

    # S 用原始坐标导出。以原求解器的对角尺度解等价线性方程，检查未经缩放的残差。
    # e 为预测减观测，因此块权重减小时方向取正号。零组开发块保留整行零。
    action = (np.linalg.solve(scaled,(score/d).T).T/d)
    back = S@action.T
    mag = np.abs(S)@np.abs(action.T)+np.abs(score.T)
    solve_error, solve_limit = _roundoff(back, score.T, mag, 4*p+8, "分块方向回代不符")
    groups = np.bincount(slot, minlength=len(index))
    images = np.bincount(slot[i[i>=anchor]-anchor], minlength=len(index))
    _check(np.all(action[groups == 0] == 0) and np.all(score[groups == 0] == 0), "空块产生非零响应")
    _check(groups.sum() == len(ids) and images.sum() == (i>=anchor).sum(), "开发块计数不完整")

    values = dict(**labels, block_index=index, block_frames=np.bincount(block)[index],
                  block_groups=groups, block_observations=images, training_index=ids, anchor_groups=anchor,
                  frame_count=frame_count, held=hold, group_index=i, camera_index=c,
                  state_R=R, state_C=C, state_P=P, state_X=X, upper=upper, scale_px=second.delta,
                  residual=e, weight=w, cost=cost, gradient=gradient, condition=condition,
                  condition_raw=np.linalg.cond(S), diagonal_scale=d, S=S, action=action,
                  local_gradient=b, raw_gradient=g, raw_score=raw_score, anchor_raw=anchor_raw,
                  combined_gradient=joined_gradient, raw_error=raw_error, raw_limit=raw_limit,
                  profile_gradient=profile, group_score=group_score, score=score, anchor_score=anchor_score,
                  score_error=score_error, score_limit=score_limit,
                  solve_error=solve_error.T, solve_limit=solve_limit.T)
    result = {key: np.asarray(value) for key,value in values.items()}
    _check(all(a.dtype.kind in "iufbU" and (a.dtype.kind == "U" or np.isfinite(a).all())
               for a in result.values()), "导出中含有非有限值或对象")
    from w29_curvature import curvature_calibration
    extra=curvature_calibration(second,result)
    _check(len(extra)==13 and not result.keys() & extra.keys(), "标定曲率输出字段不符")
    result.update(extra)
    return result


def portable(result):
    """只在归档时调用。Windows 不能读取 Linux 的 16 字节扩展精度浮点数组。"""
    values = dict(result)
    for name in ("state_R","state_C","state_P","state_X","cost"):
        a = result[name]
        _check(a.dtype.kind == "f" and np.isfinite(a).all(), "扩展精度状态错误")
        # 数值列便于跨平台复算。十进制列按原数据类型逐值往返验证，保留原精度及零的符号。
        text = np.asarray([np.format_float_scientific(x,unique=True) for x in a.ravel()]).reshape(a.shape)
        restored = text.astype(a.dtype)
        _check(np.array_equal(restored,a) and np.array_equal(np.signbit(restored),np.signbit(a)),
               "扩展精度原值不可往返")
        values[name] = np.asarray(a,dtype=np.float64)
        values[name+"_decimal"] = text
        _check(np.isfinite(values[name]).all(), "双精度值超限")
    values["state_significand_bits"] = np.asarray(np.finfo(result["state_R"].dtype).nmant+1,dtype=np.int64)
    _check(all(a.dtype.kind != "f" or a.dtype.itemsize <= 8 for a in values.values()), "归档仍有扩展精度数组")
    return values
