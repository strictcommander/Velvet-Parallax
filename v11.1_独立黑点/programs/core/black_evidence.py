"""用局部点密度估计未编码黑点偶然重合的支持量。仅检验整个位姿，不按误差删点。"""
from math import comb, perm, log
import numpy as np
from scipy.special import expit
from calib_optics import project
from rigid_bundle import transform


def chernoff(probability, count):
    """独立伯努利和的右尾对数界。这里的独立性只是假定，输出不能解读为真值置信度。"""
    p = np.asarray(probability, float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not 0 <= count <= len(p):
        raise ValueError('局部密度模型或观测数无效')
    count -= int((p == 1.).sum())
    valid = p[(p > 0.) & (p < 1.)]
    if count <= valid.sum():
        return 0.
    if count > len(valid):
        return -np.inf
    a = np.log(valid)
    if count == len(valid):
        return float(a.sum())
    b = np.log1p(-valid)
    odds = a-b
    low = 0.
    high = max(1., float(log(count/(len(valid)-count))-odds.min()))
    for _ in range(32):
        t = (low+high)/2
        if expit(odds+t).sum() > count:
            high = t
        else:
            low = t
    return min(0., float(np.logaddexp(a+t, b).sum()-count*t))


def coincidence(views, body, fit, radius, neighbors=12, *, predetermined=False):
    """在各投影处，条件于第 k 近暗峰的距离，用局部均匀点模型估计重合数。

    计入多个检验尺度、全局初始四对身份排列和相机数量。被选中的暗峰没有再次拟合。
    当且仅当投影已经在读取本帧前确定时，按一个固定假设检验。另行校正方向和分组次数。
    重叠圆、空间规律及同帧优化会造成相关性，须另作错配对照和跨机验证。
    """
    if radius <= 0 or neighbors < 2 or len(body) < 4:
        raise ValueError('重合检验输入错误')
    uv = project(transform(fit['pose'], body), views.T, views.P)[0].swapaxes(0, 1)
    dist = np.linalg.norm(uv-fit['obs'], axis=-1)
    size = 0
    statistic = []
    for k in views.cameras:
        tree = views.tree[k]
        rank = min(tree.n, neighbors)
        if rank < 2:
            continue
        size += 4*comb(tree.n, 4)*perm(len(body), 4)
        d = tree.query(uv[k], k=[rank])[0][:, 0]
        statistic.append((d, rank, dist[k]))
    scales = radius/np.array([8., 4., 2., 1.])
    considered = 1 if predetermined else max(size, fit.get('tested', 1), 1)
    trials = log(len(scales)*considered)
    rows = []
    for scale in scales:
        pieces = []
        found = 0
        for d, rank, errors in statistic:
            w = scale / np.maximum(scale, d)
            p = 1.-(1.-w*w)**(rank-1)
            pieces.append(p)
            found += int((errors <= scale).sum())
        p = np.concatenate(pieces) if pieces else np.empty(0)
        rows.append((scale, found, p.sum(), (trials+chernoff(p, found))/log(10.)))
    return np.asarray(rows)
