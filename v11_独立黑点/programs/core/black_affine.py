"""黑点三角形周围的重心坐标。仅对局部近似仿射的实测点集产生重识别假设。"""
from itertools import combinations, permutations
import cv2
import numpy as np
from scipy.spatial import cKDTree
from black_motion import camera_proposals
from black_link import view
from black_atlas import reciprocal


def triangles(x, neighbors):
    """以每个点及其临近点组成局部三角形，删去重复的无向索引。"""
    d = min(neighbors+1, len(x))
    if d < 3:
        return np.empty((0, 3), int)
    _, index = cKDTree(x).query(x, k=d)
    pairs = np.asarray([(0, a, b) for a, b in combinations(range(1, d), 2)])
    vertices = index[:, pairs].reshape(-1, 3)
    return np.unique(np.sort(vertices, axis=1), axis=0)


def signatures(x, neighbors=7, context=4, order=3):
    """局部三角形的重心坐标对任意可逆仿射变换保持不变。"""
    if order < 2 or context < order:
        raise ValueError('三角形外须提供足够的独立约束点')
    empty = (np.empty((0, 3*order)), np.empty((0, 3+order), int))
    if len(x) < context+3:
        return empty
    vertices = triangles(x, neighbors)
    a, b, c = x[vertices].transpose(1, 0, 2)
    sides = np.stack([b-a, c-a], axis=2)
    # 退化三角形坐标无法唯一确定。观测噪声变换的条件数由残差检验另行体现。
    good = np.linalg.matrix_rank(sides) == 2
    matrix = np.linalg.inv(sides[good])
    if not len(matrix):
        return empty
    vertices = vertices[good]
    o = x[vertices].mean(1)
    idx = cKDTree(x).query(o, k=min(max(2*neighbors, context+3), len(x)))[1]
    offset = (x[idx]-o[:, None, :]) @ matrix.transpose(0, 2, 1)
    bary = np.concatenate((-offset.sum(2, keepdims=True), offset), 2)
    dist = np.einsum('ijk,ijk->ij', bary, bary)
    dist[(idx[:, :, None] == vertices[:, None, :]).any(2)] = np.inf
    near = np.argsort(dist, axis=1)[:, :context]
    subset = np.asarray(list(combinations(range(context), order)))
    slot = near[:, subset]
    batch = np.arange(len(vertices))[:, None, None]
    descriptor = bary[batch, slot].reshape(-1, order*3)
    basis = np.repeat(vertices, len(subset), axis=0)
    code = np.column_stack((basis, idx[batch, slot].reshape(-1, order)))
    return descriptor, code


class AffineIndex:
    """同一组邻域点的顶点顺序可交换。预先枚举六种排列，查询时不偏好朝向。"""
    def __init__(self, xy, labels, *, neighbors=7, context=4, order=3):
        self.params = (neighbors, context, order)
        self.labels = np.asarray(labels, int)
        self.xy = np.asarray(xy, float)
        D, idx = signatures(self.xy, *self.params)
        if not len(D):
            raise ValueError('建立局部构型索引的观测不足')
        desc, code = [], []
        for p in permutations(range(3)):
            desc.append(D.reshape(-1, order, 3)[:, :, list(p)].reshape(-1, order*3))
            code.append(np.column_stack([idx[:, list(p)], idx[:, 3:]]))
        self.tree = cKDTree(np.vstack(desc))
        self.code = np.vstack(code)

    def vote(self, points, tolerance):
        D, idx = signatures(points, *self.params)
        score = np.zeros((len(self.xy), len(points)), float)
        if not len(D):
            return score
        distance, q = self.tree.query(D, k=2, distance_upper_bound=tolerance)
        use = np.isfinite(distance[:, 0]) & (distance[:, 1] > 0)
        d = distance[use, 0]
        # 以描述子邻域的一致性及相对于第二近邻的区分度计票。
        w = (1.-(d/tolerance)**2)*(1.-d/np.minimum(distance[use, 1], tolerance))
        i = self.code[q[use, 0]]
        j = idx[use]
        np.add.at(score, (i, j), w[:, None])
        return score

    def register(self, observed, k, T, P, body, tolerance, distance):
        uv = view(observed, P[k])
        vote = self.vote(uv, distance)
        i, j = reciprocal(vote)
        if len(i) < 4:
            return [], dict(matches=len(i), strong=0)
        ranking = np.argsort(-vote[i,j], kind='stable')
        i, j = i[ranking], j[ranking]
        H, selected = cv2.findHomography(self.xy[i], uv[j], cv2.USAC_PROSAC,
                                       tolerance, maxIters=10000, confidence=.999)
        if H is None or int(selected.sum()) < 4:
            return [], dict(matches=len(i), strong=0)
        sel = selected.ravel().astype(bool)
        labels = self.labels[i[sel]]
        poses = camera_proposals(T,P,k,body,labels,observed[j[sel]],tolerance)
        return poses, dict(matches=len(i), strong=int(sel.sum()))
