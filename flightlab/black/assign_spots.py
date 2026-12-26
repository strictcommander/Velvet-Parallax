"""用纯黑点构型与相机投影进行多机身份指派。保留未解和多解。"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from constellation import one_to_one
from rigid_bundle import RigidBundle, transform
from calib_optics import project


class Views:
    """单个同步时刻的逐机测量，行号始终指回原始候选。"""
    def __init__(self, T, P, cam, xy, ids=None):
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
        self.by_cam = [np.flatnonzero(self.cam == k) for k in range(len(T))]
        self.tree = [cKDTree(self.xy[a]) for a in self.by_cam]

    def lower_bound(self, body, poses, radius, chunk=256):
        """不施加一对一约束时的代价下界，批量比较位姿假设。"""
        scores = np.empty(len(poses))
        for offset in range(0, len(poses), chunk):
            H = poses[offset:offset+chunk]
            uv, z = project(transform(H, body), self.T, self.P)
            good = np.isfinite(uv).all((1, 2, 3)) & (z > 0).all((1, 2))
            s = np.full(len(H), np.inf)
            s[good] = 0
            for c, tree in enumerate(self.tree):
                d = tree.query(uv[good, :, c], distance_upper_bound=radius)[0]
                s[good] += np.square(np.minimum(d, radius)).sum(1)
            scores[offset:offset+len(H)] = s
        return scores

    def assign(self, body, pose, radius):
        """以漏检代价和像素误差平方联合指派。没有隐含的区域筛选。"""
        uv, z = project(transform(pose, body), self.T, self.P)
        if not (z > 0).all():
            raise ValueError('投影深度不为正')
        ids = np.full((len(self.T), len(body)), -1, int)
        obs = np.full((len(self.T), len(body), 2), np.nan)
        cost = 0.
        for c, group in enumerate(self.by_cam):
            d = cdist(uv[:, c], self.xy[group], metric='sqeuclidean')
            link, loss = one_to_one(d, radius**2)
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
            if seen.sum() < 3 or np.linalg.matrix_rank(body[seen]-body[seen].mean(0)) < 2:
                return dict(status='非共线身份不足', n=int(seen.sum()))
            fit = RigidBundle(self.T, self.P, obs[None])
            _, H, info = fit.solve(body, pose[None])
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
