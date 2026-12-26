"""对三维共视约束不足的开发或验收帧做独立位姿分支核查。绝不修改像素、相机、构型或身份。"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from black_group import check
from calib_optics import camera_frame, project
from calib_scene import points
from calib_systematic import Profile
from rigid_bundle import RigidBundle, ensure_rotation, transform


def spatial_rank(x):
    """三个非共线的双目物点可由保向刚体变换确定六个自由度。"""
    if len(x) <= 1:
        return 0
    return int(np.linalg.matrix_rank(x-x.mean(0)))


def dominant_labels(J, labels):
    """选出在某个位姿方向上提供过半信息的身份。所有相机中的同身份组成一个块。"""
    M = J.reshape(-1, 6)
    if np.linalg.matrix_rank(M) != 6:
        raise ArithmeticError('输入位姿导数不满秩')
    # 投影帽子矩阵为 QQᵀ。块的最大特征值大于 1/2，等价于存在方向使该块信息超过其余信息之和。
    # 总迹固定为 6，故严格超半的块最多 11 个，与画面内测量数无关。
    Q = np.linalg.qr(M, mode='reduced')[0].reshape(-1, 2, 6)
    H = np.zeros((int(labels.max())+1, 6, 6))
    np.add.at(H, labels, Q.transpose(0, 2, 1) @ Q)
    candidates = np.flatnonzero(np.trace(H, axis1=1, axis2=2) > .5)
    primary = np.linalg.eigvalsh(H[candidates])[:, -1]
    return [(int(label), float(v)) for label, v in zip(candidates, primary) if v > .5]


def camera_seeds(camera, T, P, body, obs):
    """以单机透视和单机平面双解生成初值。平面化只用于初值，正式代价始终用原始三维构型。"""
    present = np.isfinite(obs[:, 0])
    X = body[present]
    if len(X) < 3 or spatial_rank(X) < 2:
        return
    normalized = np.ascontiguousarray(points(obs[present], P))
    center = X.mean(0)
    local = X-center
    # OpenCV 5.0.0 的 SQPnP 要求归一化像平面两坐标的总体方差之和不小于 1e-5。
    # 这是单机初值的定义域，不对任何身份或像素设置误差门限。
    spread = float(np.var(normalized, axis=0).sum())
    if not np.isfinite(spread):
        raise ArithmeticError('去畸变射线方差非有限值')
    trials = []
    if spread >= 1.e-5:
        trials.append(('SQPnP', cv2.SOLVEPNP_SQPNP, local, np.eye(3)))
    else:
        yield f'SQPnP_{camera}', None, f'SQPnP 无定义，归一化总方差 {spread:.17g} 小于 1e-5'
    if len(X) >= 4:
        basis = np.linalg.svd(local, full_matrices=False)[2]
        basis[2] = np.cross(basis[0], basis[1])
        xy = local @ basis.T
        xy[:, 2] = 0.
        trials.append(('IPPE', cv2.SOLVEPNP_IPPE, xy, basis))
    for label, method, xyz, axes in trials:
        stem = f'{label}_{camera}'
        count, rot, tr, *_ = cv2.solvePnPGeneric(
            np.ascontiguousarray(xyz), normalized, np.eye(3), np.zeros(5), flags=method)
        if not count:
            yield stem, None, '单机无解'
        for j in range(count):
            name = stem+'_'+str(j)
            if not np.isfinite(rot[j]).all() or not np.isfinite(tr[j]).all():
                yield name, None, '单机初始化非有限值'
                continue
            R = T[:, :3].T @ Rotation.from_rotvec(rot[j].ravel()).as_matrix() @ axes
            t = T[:, :3].T @ (tr[j].ravel()-T[:, 3])-R @ center
            yield name, np.column_stack((R, t)), ''


def turn(a, b):
    return float(np.degrees(Rotation.from_matrix(a[:, :3] @ b[:, :3].T).magnitude()))


def solve(task):
    index, frame, body, T, P, cameras, x, h = task
    measured = np.isfinite(x[..., 0])
    reference = RigidBundle(T, P, x[None], scale=1.)
    baseline, _, _, J, _ = reference.terms(body, h[None], True)
    dominant = dominant_labels(J, reference.b)
    entries = []
    accepted = []

    def starts():
        yield '本帧', h, ''
        for label, _ in dominant:
            # 留一整个身份只作用于初始化。记录该身份全部相机的测量，后续完整恢复。
            subset = x.copy()
            subset[:, label] = np.nan
            name = f'留身份_{label}'
            remaining = np.isfinite(subset[..., 0]).any(0)
            if spatial_rank(body[remaining]) < 2:
                yield name, None, '余下身份不足以确定刚体'
                continue
            try:
                state, _ = Profile(body, T, P, subset[None], h[None]).fit()
            except ArithmeticError as error:
                yield name, None, '留身份初值未解 '+str(error)
                continue
            yield name, state[-1][0], ''
        for camera in cameras:
            yield from camera_seeds(camera, T[camera], P[camera], body, x[camera])

    def record(item, pose):
        ensure_rotation(pose[:, :3])
        _, z = project(transform(pose, body), T, P)
        if not (z[:, cameras] > 0).all():
            item['status'] = '构型含相机后方点'
            return
        cost = reference.terms(body, pose[None])
        if not np.isfinite(cost):
            raise ArithmeticError('完整构型的重投影代价非有限')
        item.update(status='完整观测', cost=float(cost), angle_before_deg=turn(pose, h),
                    pose=pose.tolist())
        accepted.append((float(cost), len(entries)-1, pose))

    entries.append(dict(source='原始输入', observations=len(reference.b)))
    record(entries[0], h)
    if not accepted:
        raise ValueError('输入构型不在所选相机前方')
    for source, seed, reason in starts():
        item = dict(source=source, status=reason, observations=len(reference.b))
        entries.append(item)
        if seed is None:
            continue
        item['seed_angle_deg'] = turn(seed, h)
        solver = Profile(body, T, P, x[None], seed[None])
        try:
            solution, trace = solver.fit()
        except ArithmeticError as error:
            item['status'] = '全观测未解 '+str(error)
            continue
        item['steps'] = len(trace)-1
        record(item, solution[-1][0])

    value, winner, final = min(accepted, key=lambda k:k[:2])
    for cost, j, candidate in accepted:
        entries[j].update(angle_to_best_deg=turn(candidate, final), cost_gap=cost-value)
    review = dict(frame=int(frame), observations=int(measured.sum()), stereo=int((measured.sum(0)>=2).sum()),
                  dominant=dominant, selected=winner, original_cost=float(baseline), final_cost=value,
                  angle_change_deg=turn(h, final), candidates=entries)
    return index, final, review


def refine_branches(pool, result, workers=4):
    """仅对没有三枚非共线共视点的已解时刻生成分支，返回新字典和全部逐帧诊断。

    固定指派，沿用尺度 1 px 的二维伪 Huber。原 score 的漏检常数不变。
    原指派的证据、历史计数、时间和状态仍描述初始识别，分支复核另附诊断。
    """
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('并行数应为正整数')
    begin = perf_counter()
    check(pool, result)
    T, P, body = result['T'], result['P'], result['body']
    camera_frame(T, P)
    if not np.isfinite(body).all():
        raise ValueError('输入三维构型缺失')
    cams = tuple(int(c) for c in result['cameras'])
    if not cams or len(cams) != len(set(cams)) or not set(cams).issubset(range(len(T))):
        raise ValueError('机位索引不正确')
    solved = np.isfinite(result['pose'][:, 0, 0])
    tasks = []
    for j in np.flatnonzero(solved):
        visible = result['ids'][j] >= 0
        stereo = visible.sum(axis=0) >= 2
        if spatial_rank(body[stereo]) < 2:
            tasks.append((int(j), int(result['frames'][j]), body, T, P, cams,
                          result['obs'][j], result['pose'][j]))
    revised = dict(result)
    revised['pose'] = result['pose'].copy()
    if 'score' in result:
        revised['score'] = result['score'].copy()
    count = min(workers, len(tasks), len(os.sched_getaffinity(0)))
    if count > 1:
        with ProcessPoolExecutor(max_workers=count, mp_context=mp.get_context('fork')) as executor:
            updates = list(executor.map(solve, tasks))
    else:
        updates = list(map(solve, tasks))
    reports = []
    for i, pose, review in updates:
        revised['pose'][i] = pose
        if 'score' in revised:
            revised['score'][i] += review['final_cost']-review['original_cost']
        reports.append(review)
    check(pool, revised)
    summary = dict(frames=len(solved), solved=int(solved.sum()), triggered=len(tasks),
                   observations=int((result['ids'] >= 0).sum()), workers=count, scale_px=1.,
                   rule='共视身份不足三个非共线点。身份块最大杠杆率严格大于二分之一才生成留身份初值。',
                   seconds=perf_counter()-begin, rows=reports)
    return revised, summary
