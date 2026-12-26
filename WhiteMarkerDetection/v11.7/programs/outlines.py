"""用本次新求出的标记姿态重新标定边线。无法双向初始化时记录原因，不生成轮廓位姿。"""
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import numpy as np
from reconstruction import save
import back_geometry as geom
import back_edges as edges
import back_pose as underside
import back_full as complete
import joint_pose
from motion_measure import motion_metadata
from tracks import FRAMES

def construct(folder, T, P, C, X, poses, obs, processes):
    pair, inner, basis = geom.prepare_model()
    train = geom.frame_pack(26, T, P, C, X, poses, obs)
    if not train:
        raise ValueError('本次重放没有可校准边线的观测')
    jobs = ((f, c, T, P, pair, inner, poses[f - geom.FIRST], 30, 64) for f, c in train)
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(edges.capture, jobs))
    uv, nrm, data, valid, grad, ds, _, _, _ = map(np.asarray, zip(*rows))
    with (folder / 'profiles.npz').open('xb') as fp:
        np.savez(fp, uv=uv, normal=nrm, profiles=data, valid=valid, grad=grad, spacing=ds, pairs=pair, inside=inner, basis=basis, keys=np.asarray(train))
    edges.calibrate(folder, folder, processes)
    return folder / 'lines.npz'

def gaps(poses,check=False):
    measured = np.isfinite(poses[:, 0, 0])
    anchors = measured & ~geom.blind_mask() & ~geom.validation_frames()
    valid, missing = ([], [])
    mask=measured&geom.blind_mask()&~geom.validation_frames() if check else ~measured
    indices = np.flatnonzero(mask)
    for _, group in groupby(enumerate(indices), key=lambda row: row[1] - row[0]):
        section = [j for _, j in group]
        i, k = (section[0], section[-1])
        bounds = (int(FRAMES[i]), int(FRAMES[k]))
        if anchors[:i].sum() < 2 or anchors[k + 1:].sum() < 2:
            missing.append(dict(frames=bounds, reason='两端各需至少两次独立标记姿态'))
        else:
            valid.append(bounds)
    return (valid, missing)

def solve(version, out, current, T, P, X, poses, obs, processes):
    folder = out / 'outline'
    folder.mkdir()
    intervals, missing = gaps(poses)
    checks, absent = gaps(poses,check=True)
    save(folder / 'intervals.json', dict(candidate=intervals, unobservable=missing, checks=checks, check_missing=absent, definition='仅从本次独立姿态确定空缺，轮廓不增加标记观测'))
    result = poses.copy()
    valid = np.zeros(len(poses), bool)
    if not intervals:
        return result, valid, valid.copy()
    centers = -np.einsum('cij,ci->cj', T[:, :, :3], T[:, :, 3])
    # 只把开发区的非对照标记传入形状估计、初值和运动估计。
    # 预留段在这里只能贡献“该帧是否缺测”这一布尔量，坐标在本行前已与候选区间分离。
    training = ~(geom.blind_mask() | geom.validation_frames())
    train_poses = np.full_like(poses, np.nan)
    train_obs = np.full_like(obs, np.nan)
    train_poses[training] = poses[training]
    train_obs[training] = obs[training]
    path = construct(folder, T, P, centers, X, train_poses, train_obs, processes)
    data = (T, P, centers, X, train_poses, train_obs, current)
    measure = complete.measure
    shape = underside.pack(path)
    target,check = measure(folder, intervals, data, shape, path, version, processes, checks)
    primary = underside.select(target)
    with np.load(folder / 'evidence.npz') as rec:
        ticks = rec['relative_seconds'].mean(1)
    # 运动统计不包括原留出段、遮挡考题和待测轮廓。联合测量前冻结时间模型。
    model = motion_metadata(folder, train_poses, train_obs, ticks, primary['target'])
    solution = joint_pose.optimize(folder, primary, shape, model, processes)
    valid = solution['valid']
    if np.any(valid & np.isfinite(poses[:, 0, 0])) or np.any(valid & ~solution['target']):
        raise ArithmeticError('轮廓和标记的姿态范围冲突')
    result[valid] = solution['poses'][valid]
    with (folder / 'analysis.npz').open('xb') as fp:
        np.savez(fp, **solution)
    if check is not None:
        from outline_check import evaluate
        independent = underside.select(check)
        audit = joint_pose.optimize(check.parent, independent, shape, model, processes)
        evaluate(check.parent, audit, poses, obs)
    return result, valid, solution['time_prior']
