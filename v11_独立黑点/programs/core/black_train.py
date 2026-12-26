"""在开发时段交替拟合相机、黑点构型和自由刚体运动，冻结前不打开外层留出。"""
from dataclasses import replace, asdict
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from black_data import FRAMES, CAMERAS, archive, report, load, holdout
from black_build import initial_map, optimize
from black_replay import Policy, Reference, Atlas
from black_group import parallel, score, overlap
from black_extend import expand
from black_sparse import SparseReference, sections
from calib_identify import station
from calib_blocks import calibrate


def presolve(pool, seed, bank, policy, workers):
    """首轮只用开发时段进行分窗跟踪。"""
    if pool.mode != 'development' or not np.array_equal(pool.frames, FRAMES[~holdout(FRAMES)]):
        raise ValueError('首次建图需要完整开发段')
    scene = Reference(seed['T'], seed['P'], seed['body'], bank.views)
    return parallel(pool, scene, range(len(CAMERAS)), policy, workers=workers, width=32)


def update(pool, data, fixed, scene_file, folder, *, stride=4, static_weight=4., keep_camera=False):
    """等间隔标定时刻从原始帧号确定。所有实测保留在全段形状和姿态的拟合内。"""
    if pool.mode != 'development' or holdout(data['frames']).any() or stride < 1:
        raise ValueError('标定时段或采样间隔错误')
    pool.validate(data['frames'], data['ids'], data['obs'])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    if keep_camera:
        T, P = data['T'], data['P']
        archive(folder/'cameras.npz', T=T, P=P, cameras=np.asarray(CAMERAS),
                coordinate_system='reference_camera')
    else:
        ix = (data['frames']-int(FRAMES[0])) % stride == 0
        f = data['frames'][ix]
        obs = data['obs'][ix].swapaxes(1, 2)
        args = SimpleNamespace(method='radial', fixed_centers=False, fit_focal=False,
                               static_weight=static_weight)
        T, P, audit = calibrate(args, station(scene_file), [(f, obs, None)], folder, 'cameras')
        report(folder/'机位摘要.json', dict(**audit, stride=stride, static_weight=static_weight))
    fit, trace = optimize(data, T, P, fixed)
    archive(folder/'联合拟合.npz', **fit)
    report(folder/'联合摘要.json', dict(trace=trace, metrics=score(fit)))
    return fit


def prepare(pool, station_file, folder, policy, workers, *, keep_camera=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    seed, bank = initial_map(pool, station_file, folder/'结构起点', policy, refine_cameras=not keep_camera)
    raw = presolve(pool, seed, bank, policy, workers)
    archive(folder/'首次指派.npz', **raw)
    report(folder/'首次摘要.json', score(raw))
    base = int(seed['frames'][(len(seed['frames'])-1)//2])
    calibrated = update(pool, raw, base, station_file, folder/'镜头与结构', keep_camera=keep_camera)
    prior = presolve(pool, calibrated, bank, policy, workers)
    archive(folder/'主构型指派.npz', **prior)
    report(folder/'主构型摘要.json', dict(summary=score(prior), common=overlap(raw, prior)))
    extended, sparse = expand(pool, prior, folder/'扩展', policy)
    archive(folder/'新构型.npz', body=extended, sparse=sparse, T=prior['T'], P=prior['P'], fixed=base)
    return bank, prior, extended, sparse, base


def references(data, bank, policy, *, metric_length=.004, pixels=1.5):
    """相机坐标单位为米。共视索引只在能形成跨机稳定三角形时存在。"""
    T, P, body, labels = (data[k] for k in ('T', 'P', 'body', 'sparse'))
    scene = Reference(T, P, body, bank.views)
    scene.sparse = (SparseReference(T, P, body, labels, length=metric_length, pixel=pixels)
                    if len(labels) >= 7 else None)
    scene.sparse_policy = replace(policy, minimum=5, radius=6., margin=5.)
    return scene
