"""严格留一机。其余相机和留出相机彼此看不到当帧测量或历史状态，分别完成身份指派后才比较。"""
import numpy as np
from black_data import CAMERAS, archive, holdout, report
from verify_geometry import _project, _calibration, _check_array, triangulate, distribution
from rigid_bundle import transform


def association_difference(frames, a, b):
    """同一原始测量在两次独立求解中的身份分歧与可核对切换，均不冒充人工真值。"""
    if a.shape != b.shape or a.shape[:2] != (len(frames), len(CAMERAS)):
        raise ValueError('身份指派形状不一致')
    counterpart = np.full_like(a, -1)
    if a.ndim != 3 or a.dtype.kind != 'i' or b.dtype.kind != 'i':
        raise ValueError('需要帧、机位、身份三维整数表')
    # 候选号在原始图像库内全局唯一，直接求两次独立指派的交集即可。
    ia, ib = np.where(a.ravel() >= 0)[0], np.where(b.ravel() >= 0)[0]
    va, vb = a.ravel()[ia], b.ravel()[ib]
    if len(va) != len(np.unique(va)) or len(vb) != len(np.unique(vb)):
        raise ValueError('一个原始测量分配给多个身份')
    _, left, right = np.intersect1d(va, vb, return_indices=True, assume_unique=True)
    m = a.shape[2]
    if not np.array_equal(ia[left]//m, ib[right]//m):
        raise ValueError('同一原始暗峰跨越机位或帧号')
    counterpart.flat[ia[left]] = ib[right] % m
    valid = counterpart >= 0
    conflict = valid & (np.arange(a.shape[2]) != counterpart)
    comparable = np.zeros_like(valid)
    change = np.zeros_like(valid)
    contiguous = (np.diff(frames) == 1) & (np.diff(holdout(frames)) == 0)
    comparable[1:] = valid[:-1] & valid[1:] & contiguous[:, None, None]
    change[1:] = comparable[1:] & (counterpart[1:] != counterpart[:-1])
    return dict(associated=valid, conflict=conflict, compared_steps=comparable, discrepancies=change,
                assigned_elsewhere=counterpart)


def camera_check(T, P, body, pool, full, held, triple, folder):
    """每台相机分别提供一次独立观测和一次排除该机的求解。拒绝混入被留相机。"""
    T,P = _calibration(T,P)
    frames = pool.frames
    n, m = len(frames), len(body)
    shape = (n, len(CAMERAS), m)
    if len(triple) != len(CAMERAS) or len(held) != len(CAMERAS):
        raise ValueError('留机实验必须覆盖所有相机')
    obs = np.full(shape+(2,), np.nan)
    ids = np.full(shape, -1, int)
    xyz = np.full(shape+(3,), np.nan)
    pose_xyz = np.full_like(xyz, np.nan)
    support = np.zeros(shape, np.int32)
    def check(solution, cameras):
        if (not np.array_equal(solution['frames'], frames)
                or not np.array_equal(solution['cameras'], cameras)
                or not np.array_equal(solution['T'], T)
                or not np.array_equal(solution['P'], P)
                or not np.array_equal(solution['body'], body)
                or solution['ids'].shape != shape):
            raise ValueError('留机验证的时段、相机、身份或冻结模型不一致')
        pool.validate(frames, solution['ids'], solution['obs'])
        for k in range(len(CAMERAS)):
            if k not in cameras and (solution['ids'][:, k] >= 0).any():
                raise ValueError('身份求解读到了未授权的相机')
    check(full, list(range(len(CAMERAS))))
    for c in range(len(CAMERAS)):
        check(held[c], [c])
        check(triple[c], [i for i in range(len(CAMERAS)) if i != c])
        obs[:, c] = held[c]['obs'][:, c]
        ids[:, c] = held[c]['ids'][:, c]
        measurements = triple[c]['obs'].swapaxes(1, 2)
        support[:, c] = np.isfinite(measurements[..., 0]).sum(-1)
        # 其余机位不足两台的格子保持未解，分母与逐项状态照常保留。
        where = support[:, c] >= 2
        if where.any():
            xyz[:, c][where] = triangulate(measurements[where], T, P)['xyz']
        pose_xyz[:, c] = transform(triple[c]['pose'], body)
    pool.validate(frames, ids, obs)
    def predict(values):
        _check_array(values,(3,),'世界点')
        return np.stack([_project(values[:,c],T[c:c+1],P[c:c+1])[0][...,0,:]
                         for c in range(len(CAMERAS))],1)
    direct = predict(xyz)
    from_body = predict(pose_xyz)
    error = np.linalg.norm(direct-obs, axis=-1)
    pose_error = np.linalg.norm(from_body-obs, axis=-1)
    checked = ids >= 0
    eligible = checked & (support >= 2)
    diagnostics = association_difference(frames, ids, full['ids'])
    summary = dict(method='单机独立分配身份，再用其余相机独立的同一身份预测。没有按预测坐标反选像点。',
                   interpretation='单机和多机冲突为算法间分歧，不等同于有外部真值的错误或身份切换数。')
    for label, period in [('all', np.ones(n, bool)), ('development', ~holdout(frames)),
                          ('holdout', holdout(frames))]:
        section = {}
        for c, name in enumerate((*CAMERAS, 'combined')):
            select = period[:, None, None] & ((np.arange(len(CAMERAS))[None, :, None] == c) | (c == len(CAMERAS)))
            known = select & checked
            measurement = select & eligible
            section[name] = dict(held_observations=int(known.sum()),
                other_two_or_more=int(measurement.sum()),
                triangulation_over_all_held=distribution(error[known], pixels=True),
                triangulation_eligible=distribution(error[measurement], pixels=True),
                rigid_over_all_held=distribution(pose_error[known], pixels=True),
                **{key:int(np.sum(v & select)) for key, v in diagnostics.items() if v.dtype == bool})
        summary[label] = section
    folder.mkdir(parents=True, exist_ok=False)
    archive(folder/'留机独立观测.npz', frames=frames, observed=obs, ids=ids, n_other_views=support,
            projected_direct=direct, projected_rigid=from_body, error_direct=error,
            error_rigid=pose_error, **diagnostics)
    report(folder/'留机独立验证.json', summary)
    return summary
