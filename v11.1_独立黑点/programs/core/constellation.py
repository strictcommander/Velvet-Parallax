"""无序三维点集的刚体对应。以成对距离产生假设，保留多解供独立检验。"""
from itertools import combinations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from rigid_bundle import align, transform


def one_to_one(distance2, miss2):
    """匹配损失为距离平方，漏检为单独给定的代价。每个观测只能使用一次。"""
    d = np.asarray(distance2, float)
    if d.ndim != 2 or not 0 < miss2 < np.inf or np.isnan(d).any() or (d < 0).any():
        raise ValueError('匹配损失不合法')
    n, m = d.shape
    useful = np.flatnonzero((d < miss2).any(0))
    links = np.full(n, -1, int)
    costs = np.full(n, miss2, float)
    if len(useful):
        # 不关联的列没有机会优于漏检，不必构造它们的指派矩阵。
        trial = np.full((n, len(useful)+n), miss2, dtype=float)
        trial[:, :len(useful)] = d[:, useful]
        i, j = linear_sum_assignment(trial)
        use = trial[i, j] < miss2
        ix = i[use]
        links[ix] = useful[j[use]]
        costs[ix] = trial[ix, j[use]]
    return links, costs


def triangles(X, area):
    """三边长度排序即为三角形描述，顶点顺序用对边标记。"""
    if len(X) < 3:
        return np.empty((0, 3), int), np.empty((0, 3))
    tri = np.asarray(list(combinations(range(len(X)), 3)), int)
    a, b, c = X[tri].transpose(1, 0, 2)
    good = np.linalg.norm(np.cross(a-b, a-c), axis=-1) > 2*area
    tri = tri[good]
    lengths = np.linalg.norm(X[tri[:, [1, 2, 0]]] - X[tri[:, [2, 0, 1]]], axis=-1)
    order = np.argsort(lengths, axis=1)
    return np.take_along_axis(tri, order, axis=1), np.take_along_axis(lengths, order, axis=1)


def seeds(X, Y, tolerance, min_area):
    """只以黑点几何产生刚体初值。等腰或等边标记保留所有满足测量误差的置换。"""
    if tolerance <= 0 or min_area < 0:
        raise ValueError('需要正的距离容限和非负的最小面积')
    i, a = triangles(X, min_area)
    j, b = triangles(Y, min_area)
    p = cKDTree(a).sparse_distance_matrix(cKDTree(b), tolerance, p=np.inf, output_type='ndarray')
    left, right = p['i'], p['j']
    if not len(left):
        return np.empty((0, 3, 4))
    H = []
    for k in ((0, 1, 2), (1, 0, 2), (0, 2, 1), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        good = np.max(abs(a[left]-b[right][:, k]), axis=1) <= tolerance
        if good.any():
            H.append(align(X[i[left[good]]], Y[j[right[good]][:, k]]))
    return np.concatenate(H)


def match3(X, Y, H, radius):
    """根据当前刚体假设求最小代价的三维一对一指派。"""
    d = cdist(transform(H, X), Y, 'sqeuclidean')
    return one_to_one(d, radius**2)


def hypotheses(X, Y, radius, *, min_area=0., min_pairs=3, step=1024):
    """在离散指派和解析旋转间交替下降，返回各自不同的对应与代价。"""
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError('初始点集含无效坐标')
    if radius <= 0 or min_pairs < 3:
        raise ValueError('需有足够的非共线黑点')
    transforms = seeds(X, Y, 2*radius, min_area)
    tree = cKDTree(Y)
    found = {}
    explored = set()
    for off in range(0, len(transforms), step):
        group = transforms[off:off+step]
        # 最近邻计数是一对一匹配的上界。这里仅排除数学上不足最小点数的初值。
        dd = tree.query(transform(group, X), distance_upper_bound=radius)[0]
        for h in group[np.isfinite(dd).sum(1) >= min_pairs]:
            while True:
                index, cost = match3(X, Y, h, radius)
                key = tuple(index.tolist())
                used = index >= 0
                if used.sum() < min_pairs:
                    break
                if key in explored:
                    break
                explored.add(key)
                a, b = X[used], Y[index[used]]
                if np.linalg.matrix_rank((b-b.mean(0)).T @ (a-a.mean(0))) < 2:
                    break
                h = align(a, b)
                reindex, rcost = match3(X, Y, h, radius)
                if np.array_equal(index, reindex):
                    found[key] = (float(rcost.sum()), h, reindex)
                    break
                if rcost.sum() > cost.sum() + 1e-12 * max(1., cost.sum()):
                    raise ArithmeticError('刚体最小二乘的匹配代价上升')
    return sorted(found.values(), key=lambda a: a[0])
