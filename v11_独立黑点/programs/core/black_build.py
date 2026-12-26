"""由不含外层留出的全图暗峰和独立场地标定自动建图。"""
from pathlib import Path
import numpy as np
from black_data import CAMERAS, FRAMES, archive, calibrated, holdout, load, report
from black_extract import partitions
from black_chains import anchor, isolated
from black_seed import windows, joint_start
from black_volume import Scene
from black_replay import prepare_reference
from rigid_bundle import RigidBundle, ensure_rotation


def choose_window(pool, length=32):
    """选择最少可见机位的暗点数仍然充足的建图窗，按最弱机位的时间均值排序。"""
    if pool.mode != 'development' or not np.array_equal(pool.frames, FRAMES[~holdout(FRAMES)]):
        raise ValueError('选择建图窗时只能使用完整开发时段')
    if length < 32:
        raise ValueError('初始建图需要至少两个 16 帧的时间单元')
    reliable = pool.dark_corr > .90
    counts = np.empty((len(pool.frames), len(CAMERAS)), int)
    for t, f in enumerate(pool.frames):
        for c in range(len(CAMERAS)):
            counts[t, c] = len(isolated(pool, pool.select(f, cameras=(c,), mask=reliable)))
    scores = []
    for band in partitions(length):
        if len(band) < length or np.any(holdout(band)):
            continue
        i = np.searchsorted(pool.frames, band)
        values = counts[i]
        scores.append((float(values.min(1).mean()), float(values.mean()), int(band[0])))
    if not scores:
        raise ValueError('没有满足时间长度要求的连续建图窗')
    _, _, first = max(scores, key=lambda row:(row[0], row[1], -row[2]))
    return np.arange(first, first+length, dtype=int), counts, scores


def converged(info):
    if info['status'] not in ('相对代价收敛', '数值精度'):
        raise ArithmeticError('刚体求解未收敛 '+info['status'])


def initial_map(pool, station, folder, policy, *, refine_cameras=True):
    """求相机、帧位姿和未知三维坐标。固定已知外参模式不读取场地固定孔信息。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    T, P = calibrated(station)
    frames, count, scores = choose_window(pool)
    k = (len(frames)-1)//2
    report(folder/'建图时段.json', dict(frames=frames, center=frames[k], scores=scores,
                                      all_frames=pool.frames, strong_counts=count))
    start = anchor(pool, frames, T, P, pool.dark_corr > .90, ref=k, tolerance=8.)
    pairs = windows(start, pool, min_common=4, sigma=1., absolute=6., support=min(3, len(T)))
    archive(folder/'链与射线.npz', **start)
    archive(folder/'初始对应.npz', **pairs)
    if refine_cameras:
        from calib_ties import run
        path = folder/'初始机位'
        path.mkdir()
        run(path, Path(station), folder/'初始对应.npz', 'k1', 2, False)
        T, P = calibrated(path/'cameras.npz')
    model, meta = joint_start(pairs, T, P, .8, max_iter=80)
    converged(meta)
    ensure_rotation(model['pose'][:, :, :3])
    archive(folder/'初始模型.npz', **model)
    report(folder/'初始统计.json', meta)
    mask = np.zeros(len(pool.frame), bool)
    high = pool.dark_corr > policy.correlation
    for f in frames:
        for c in range(len(T)):
            rows = pool.select(f, cameras=(c,), mask=high)
            mask[isolated(pool, rows)] = True
    scene = Scene(T, P, pool, frames, model['pose'], mask)
    seeds, raw = scene.propose([0, k, len(frames)-1], 2.5)
    dense = scene.construct(seeds, 3.5, min_views=16, min_frames=5)
    archive(folder/'候选建图.npz', **dense, source_rows=raw)
    solver = RigidBundle(T, P, dense['obs'], scale=1.)
    shape, pose, trace = solver.solve(dense['body'], model['pose'], fixed=k, max_iter=60)
    converged(trace)
    report(folder/'联合建图.json', trace)
    fit = dict(frames=frames, T=T, P=P, body=shape, pose=pose, obs=dense['obs'],
               associations=dense['ids'])
    archive(folder/'建图.npz', **fit)
    bank = prepare_reference(fit, pool, policy)
    archive(folder/'检索.npz', **bank.serialize())
    return fit, bank


def optimize(data, T, P, fixed, *, scale=.8):
    """仅未解帧没有位姿优化变量。对所有实测点累加损失，零值缺失与实际位置分开。"""
    if holdout(data['frames']).any():
        raise ValueError('外部留出不能用于联合拟合')
    h = data['pose']
    ok = np.isfinite(h).all((1, 2))
    if np.isfinite(data['obs'][~ok]).any() or not np.isnan(h[~ok]).all():
        raise ValueError('部分姿态或未解帧存在指派，须单独保留歧义')
    frames = data['frames'][ok]
    idx = np.flatnonzero(frames == fixed)
    if len(idx) != 1:
        raise ValueError('设定的规范参考帧未解')
    solver = RigidBundle(T, P, data['obs'][ok], scale=scale)
    X, pose, trace = solver.solve(data['body'], h[ok], fixed=int(idx[0]), max_iter=60, tol=1.e-8)
    converged(trace)
    result = dict(data, T=T, P=P, pose=h.copy(), body=X)
    result['pose'][ok] = pose
    return result, trace
