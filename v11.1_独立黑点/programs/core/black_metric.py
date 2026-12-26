"""由各机暗峰交会产生三点刚体假设。全部三边参与检索，身份仍由原像素观测求解。"""
from itertools import permutations
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from spot_pairs import stereo


def distances(q):
    v = q[:, [1, 2, 0]]-q[:, [2, 0, 1]]
    return np.linalg.norm(v, axis=2)


def fit_triplets(a, b):
    """批量无镜像正交配准。共线三元组不具有可观测的转角。"""
    u = a.mean(1)
    v = b.mean(1)
    Q = (b-v[:, None]).transpose(0, 2, 1) @ (a-u[:, None])
    valid = np.linalg.matrix_rank(Q) >= 2
    left, _, right = np.linalg.svd(Q[valid])
    left[:, :, -1] *= np.sign(np.linalg.det(left @ right))[:, None]
    R = left @ right
    h = v[valid]-(R @ u[valid, :, None])[..., 0]
    return np.concatenate((R, h[:, :, None]), axis=2), valid


def candidate_triangles(edges):
    """枚举无向三元组，利用相邻关系约束空间和存储。"""
    grouped = []
    for i in range(len(edges)):
        active = np.flatnonzero(edges[i] & (np.arange(len(edges)) > i))
        j, k = np.nonzero(np.triu(edges[np.ix_(active, active)], 1))
        if len(j):
            grouped.append(np.column_stack([np.full(len(j), i), active[j], active[k]]))
    return np.vstack(grouped) if grouped else np.empty((0, 3), int)


class StereoIndex:
    def __init__(self, body, labels):
        self.body = body
        self.labels = np.unique(labels)
        if len(self.labels) < 3:
            raise ValueError('三维重识别至少需要三个建图点')
        self.indices = np.asarray(list(permutations(self.labels, 3)), int)
        table = distances(body[self.indices])
        self.maximum = float(table.max())
        self.data = cKDTree(table)

    def search(self, views, epipolar, distance):
        pairs, q, e = stereo(views.xy, views.cam, views.T, views.P, epipolar)
        details = dict(pairs=len(q), triangles=0, matches=0)
        if len(q) < 3:
            return np.empty((0, 3, 4)), details
        graph = cdist(q, q) <= self.maximum+distance
        for a in range(2):
            for b in range(2):
                graph &= pairs[:, a, None] != pairs[:, b]
        abc = candidate_triangles(graph)
        details['triangles'] = len(abc)
        keys = cKDTree(distances(q[abc]))
        result = keys.sparse_distance_matrix(self.data, distance, p=np.inf, output_type='ndarray')
        i, j = result['i'], result['j']
        H, ok = fit_triplets(self.body[self.indices[j]], q[abc[i]])
        details['matches'] = len(H)
        return H, details
