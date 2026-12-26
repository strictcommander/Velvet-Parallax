"""开发段学习反面检索身份及每机特征，固定后逐机生成匿名时间边，严格隔离时段。"""
from time import perf_counter
import numpy as np
from black_data import archive, load, holdout, report
from black_extend import incidences
from detect_links import time_links, train_banks
from black_association import associate

SUPPORT = 3
FLOOR = .90


def shared_labels(control, initial):
    """反面检索只扩展索引，不凭空增添身份。三次重复的同侧双机实测与初次建图一致。"""
    if holdout(control['frames']).any():
        raise ValueError('不允许使用留段数据更新检索索引')
    seen = control['ids'] >= 0
    angles = incidences(control['body'], control['pose'], control['T'], control['obs'])
    if not np.isfinite(angles[seen.any(2)]).all():
        raise ValueError('有观测的方向不可计算')
    votes = (((angles < 0)[:, :, None] & seen).sum(1) >= 2).sum(0)
    return np.union1d(initial, np.flatnonzero(votes >= SUPPORT)), votes


def select(pool, k):
    mask = np.zeros(len(pool.frame), bool)
    for frame in pool.frames:
        s = pool.group(frame, k)
        mask[s] = pool.dark_corr[s] > FLOOR
    return mask


def learn(pool, cameras, folder, workers):
    folder.mkdir()
    for k in cameras:
        t = perf_counter()
        bank = train_banks(pool, pool.frames, cameras=(k,), mask=select(pool, k), workers=workers)
        archive(folder/f'外观{k}.npz', **bank)
        report(folder/f'训练{k}.json', dict(frames=pool.frames, camera=k,
               triplets=len(bank[f'triplets_{k}']), seconds=perf_counter()-t))


def connect(pool, P, cameras, folder, models, workers):
    """时间连接只用指定单机的暗峰。逐机保存，供各独立视角组读取自己的边。"""
    folder.mkdir()
    for k in cameras:
        t = perf_counter()
        bank = load(models/f'外观{k}.npz')
        chain = time_links(pool, P, pool.frames, cameras=(k,), mask=select(pool, k),
                           workers=workers, bank=bank)
        archive(folder/f'时间{k}.npz', **chain)
        report(folder/f'连接{k}.json', dict(camera=k, seconds=perf_counter()-t,
               edges=len(chain['raw_a']), dual=int(chain['reliable'].sum())))


def read_edges(folder, cameras):
    data = []
    for k in cameras:
        part = load(folder/f'时间{k}.npz')
        if (not np.all(part['cam']==k) or not np.all(part['frame_b']==part['frame_a']+1)
                or not np.array_equal(holdout(part['frame_a']), holdout(part['frame_b']))):
            raise ArithmeticError('时间对应存在越界访问')
        data.append(part)
    return {key:np.concatenate([v[key] for v in data]) for key in data[0]}


def reassign(pool, result, chain, labels, policy):
    """保留相机组、几何候选的全部实测，输出空间与时间联合指派。"""
    if not np.isin(chain['cam'], result['cameras']).all():
        raise ArithmeticError('收到其他相机时间对应')
    return associate(pool, result, chain, labels,
                     radius=policy.radius, side_radius=6., scale=policy.scale)
