"""用纯黑点构型与相机投影进行多机身份指派。保留未解和多解。"""
import numpy as np
from point_rank import point_rank
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from rigid_bundle import RigidBundle, transform, loss2
from calib_optics import project


def sparse_assignment(pred, tree, radius, scale=None):
    """只存储能优于漏检的边。保留每个结构点自己的虚拟漏检列，求精确最小代价。"""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('需要正的漏检代价')
    n = len(pred)
    links = np.full(n, -1, int)
    missing = loss2(radius**2, scale)[0]
    loss = np.full(n, missing, float)
    if not n or not tree.n:
        return links, loss
    near = cKDTree(pred).sparse_distance_matrix(tree, radius, output_type='ndarray')
    near = near[near['v'] < radius]
    if not len(near):
        return links, loss
    rows, rr = np.unique(near['i'], return_inverse=True)
    cols, cc = np.unique(near['j'], return_inverse=True)
    # 每条边加相同常数，使严格零像素误差也能作为稀疏矩阵的有效边。
    m = len(rows)
    dummy = np.arange(m)
    w = np.r_[loss2(near['v']**2, scale)[0], np.full(m, missing, float)]
    graph = coo_matrix((1.+w, (np.r_[rr, dummy], np.r_[cc, dummy+len(cols)])),
                       shape=(m, m+len(cols))).tocsr()
    i, j = min_weight_full_bipartite_matching(graph)
    take = j < len(cols)
    identified = rows[i[take]]
    linked = cols[j[take]]
    links[identified] = linked
    loss[identified] = loss2(np.sum((pred[identified]-tree.data[linked])**2, 1), scale)[0]
    return links, loss


class Views:
    """单个同步时刻的逐机测量，行号始终指回原始候选。"""
    def __init__(self, T, P, cam, xy, ids=None, cameras=None, scale=None):
        if scale is not None and not (np.isfinite(scale) and scale > 0.):
            raise ValueError('定位误差尺度须为正')
        self.scale = scale
        self.T, self.P = T, P
        self.cam = np.asarray(cam)
        self.xy = np.asarray(xy, float)
        self.ids = np.arange(len(xy), dtype=int) if ids is None else np.asarray(ids, int)
        if self.xy.shape != (len(self.cam), 2) or self.ids.shape != self.cam.shape:
            raise ValueError('原图测量与相机编号不一致')
        if not np.isfinite(self.xy).all() or not np.isin(self.cam, range(len(T))).all():
            raise ValueError('相机编号或像素无效')
        if len(np.unique(self.ids)) != len(self.ids) or np.any(self.ids<0):
            raise ValueError('候选编号必须非负且唯一')
        self.cameras = tuple(range(len(T))) if cameras is None else tuple(cameras)
        if (not self.cameras or not set(self.cameras).issubset(range(len(T)))
                or len(set(self.cameras)) != len(self.cameras)
                or not np.isin(self.cam, self.cameras).all()):
            raise ValueError('未授权的机位或相机编号重复')
        self.by_cam = [np.flatnonzero(self.cam == k) for k in range(len(T))]
        self.tree = [cKDTree(self.xy[a]) for a in self.by_cam]

    def lower_bound(self, body, poses, radius, chunk=256):
        """不施加一对一约束时的代价下界，批量比较位姿假设。"""
        scores = np.empty(len(poses))
        for offset in range(0, len(poses), chunk):
            H = poses[offset:offset+chunk]
            uv, z = project(transform(H, body), self.T, self.P)
            good = np.isfinite(uv[:, :, self.cameras]).all((1, 2, 3)) & (z[:, :, self.cameras] > 0).all((1, 2))
            s = np.full(len(H), np.inf)
            s[good] = 0
            for c in self.cameras:
                d = self.tree[c].query(uv[good, :, c], distance_upper_bound=radius)[0]
                s[good] += loss2(np.square(np.minimum(d, radius)), self.scale)[0].sum(1)
            scores[offset:offset+len(H)] = s
        return scores

    def assign(self, body, pose, radius):
        """以漏检代价和像素误差平方联合指派。没有隐含的区域筛选。"""
        uv, z = project(transform(pose, body), self.T, self.P)
        if not (z[:, self.cameras] > 0).all():
            raise ValueError('投影深度不为正')
        ids = np.full((len(self.T), len(body)), -1, int)
        obs = np.full((len(self.T), len(body), 2), np.nan)
        cost = 0.
        for c in self.cameras:
            group = self.by_cam[c]
            link, loss = sparse_assignment(uv[:, c], self.tree[c], radius, self.scale)
            hit = link >= 0
            ix = group[link[hit]]
            ids[c, hit] = self.ids[ix]
            obs[c, hit] = self.xy[ix]
            cost += loss.sum()
        return cost, ids, obs

    def refine(self, body, pose, radius, *, max_iter=20):
        """从已有刚体假设优化同一帧内的对应。不会在相邻帧间修改观测。"""
        cost, ids, obs = self.assign(body, pose, radius)
        for step in range(max_iter):
            seen = (ids >= 0).any(0)
            if seen.sum() < 3 or point_rank(body[seen]) < 2:
                return dict(status='非共线身份不足', n=int(seen.sum()))
            fit = RigidBundle(self.T, self.P, obs[None], scale=self.scale)
            try:
                _, H, info = fit.solve(body, pose[None])
            except ValueError as e:
                if str(e) != '存在不可观测位姿，须保留未解状态':
                    raise
                return dict(status='不可观测位姿', n=int(seen.sum()))
            _, depth = project(transform(H[0], body), self.T, self.P)
            if not (depth[:, self.cameras] > 0).all():
                return dict(status='完整构型不在相机前方', n=int(seen.sum()))
            if info['status'] not in ('相对代价收敛', '数值精度'):
                return dict(status=info['status'], n=int(seen.sum()))
            new, pairs, points = self.assign(body, H[0], radius)
            if new > cost+1e-10*max(1., cost):
                raise ArithmeticError('指派与优化代价不单调')
            if np.array_equal(ids, pairs):
                return dict(status='固定对应收敛', n=int(seen.sum()), score=new, pose=H[0],
                            obs=points, ids=pairs, iterations=step+1)
            cost, ids, obs, pose = new, pairs, points, H[0]
        return dict(status='指派迭代未收敛', n=int((ids>=0).any(0).sum()))
