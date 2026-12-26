"""用开发段里已求解的相机相对运动建立黑点构型。仅使用实测暗峰中心。"""
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from black_data import holdout
from spot_pairs import stereo
from calib_optics import distortion, project, sum_groups
from rigid_bundle import transform


def object_cameras(T, pose):
    """把各时刻固定相机的外参写到随物体运动的坐标系中。"""
    camera = np.einsum('cij,fjk->fcik', T[:, :, :3], pose)
    camera[..., 3] += T[None, :, :, 3]
    return camera


def select_disjoint(links, reward):
    """加权集合打包。一个实际暗峰只能参与一个建图点，保留冲突规模及全局最优性。"""
    if not len(links):
        return np.empty(0, int)
    if not np.isfinite(reward).all() or (reward <= 0).any():
        raise ValueError('应提供有限正的似然增益')
    # 相同观测组合只保留该组合的最小二乘最优值。
    order = np.argsort(-reward, kind='stable')
    _, best = np.unique(links[order], axis=0, return_index=True)
    order = order[best]
    candidate = links[order]
    i, j = np.where(candidate >= 0)
    _, k, count = np.unique(candidate[i, j], return_inverse=True, return_counts=True)
    conflict = count[k] > 1
    if not conflict.any():
        return np.sort(order)
    matrix = coo_matrix((np.ones(int(conflict.sum())), (k[conflict], i[conflict])),
                        shape=(len(count), len(candidate))).tocsc()
    used = np.unique(k[conflict])
    problem = LinearConstraint(matrix[used], 0., 1.)
    solution = milp(-reward[order], integrality=1, bounds=Bounds(0., 1.),
                    constraints=problem, options={'mip_rel_gap': 0.})
    if not solution.success:
        raise ArithmeticError(solution.message)
    kept = order[solution.x > .5]
    if np.max(matrix @ (solution.x > .5)) > 1:
        raise ArithmeticError('解中发生重复占用')
    return np.sort(kept)


class Scene:
    def __init__(self, T, P, pool, frames, pose, mask):
        self.frames = np.asarray(frames)
        if holdout(frames).any() or not np.isin(frames, pool.frames).all():
            raise ValueError('构型推断只能用开发段的原始观测')
        if not np.isfinite(pose).all() or pose.shape != (len(frames), 3, 4):
            raise ValueError('请单列未求解帧，不能将缺失位置当作投影输入')
        self.T, self.P, self.pool, self.pose = T, P, pool, pose
        self.cameras = object_cameras(T, pose).reshape(-1, 3, 4)
        self.lens = np.tile(P, (len(frames), 1))
        self.groups = [pool.select(f, cameras=(c,), mask=mask)
                       for f in self.frames for c in range(len(T))]
        self.trees = [cKDTree(pool.xy[idx]) for idx in self.groups]

    def propose(self, times, tolerance):
        candidates = []
        origins = []
        for t in times:
            ids = np.concatenate(self.groups[t*len(self.T):(t+1)*len(self.T)])
            pairs, xyz, _ = stereo(self.pool.xy[ids], self.pool.cam[ids], self.T, self.P, tolerance)
            candidates.append((xyz-self.pose[t, :, 3]) @ self.pose[t, :, :3])
            origins.append(ids[pairs])
        return np.concatenate(candidates), np.concatenate(origins)

    def obs(self, X, radius):
        """本函数只计算最近测量和截断似然。未匹配的投影不会进入观测文件。"""
        n = len(X)
        ids = np.full((n, len(self.trees)), -1, int)
        benefit = np.zeros(n)
        uv, depth = project(X, self.cameras, self.lens)
        for c, (group, tree) in enumerate(zip(self.groups, self.trees)):
            sel = np.flatnonzero((depth[:, c] > 0) & np.isfinite(uv[:, c]).all(1))
            d, index = tree.query(uv[sel, c], distance_upper_bound=radius)
            ok = np.isfinite(d)
            rows = sel[ok]
            ids[rows, c] = group[index[ok]]
            benefit[rows] += 1.-(d[ok]/radius)**2
        return ids, benefit

    def system(self, X, ids):
        i, j = np.nonzero(ids >= 0)
        R = self.cameras[j, :, :3]
        b = self.cameras[j, :, 3]
        x = (R @ X[i, :, None])[..., 0]+b
        pred, jac, _ = distortion(x, self.lens[j], True)
        J = jac @ R
        residual = pred - self.pool.xy[ids[i, j]]
        A = sum_groups(J.transpose(0, 2, 1) @ J, i, len(X))
        g = sum_groups((J.transpose(0, 2, 1) @ residual[..., None])[..., 0], i, len(X))
        return A, g, i, j, R, b, residual

    def mode(self, initial, radius, *, max_iter=30):
        """交替最近观测指派与无约束重投影拟合。秩亏、非正深度和不收敛单列。"""
        X = np.asarray(initial, float).copy()
        ids, start = self.obs(X, radius)
        score = start.copy()
        state = np.full(len(X), '达到上限', dtype='U10')
        active = np.arange(len(X))
        for _ in range(max_iter):
            active = active[np.count_nonzero(ids[active] >= 0, axis=1) >= 2]
            if not len(active):
                break
            point = X[active]
            A, g, i, j, R, b, residual = self.system(point, ids[active])
            ok = np.linalg.matrix_rank(A) == 3
            state[active[~ok]] = '射线秩亏'
            step = np.zeros_like(point)
            step[ok] = np.linalg.solve(A[ok], -g[ok, :, None])[..., 0]
            trial = point+step
            new = (R @ trial[i, :, None])[..., 0]+b
            forward = np.ones(len(trial), bool)
            forward[i[new[:, 2] <= 0]] = False
            state[active[ok & ~forward]] = '非正深度'
            ok &= forward
            if not np.any(ok):
                break
            ix = active[ok]
            next_ids, gain = self.obs(trial[ok], radius)
            change = gain-score[ix]
            worse = change < -1.e-9
            state[ix[worse]] = '步长未下降'
            same = np.all(ids[ix] == next_ids, axis=1)
            converged = same & (np.abs(change) < 1.e-9) & ~worse
            state[ix[converged]] = '收敛'
            keep = ix[~worse]
            X[keep] = trial[ok][~worse]
            ids[keep] = next_ids[~worse]
            score[keep] = gain[~worse]
            active = ix[~worse & ~converged]
        state[(ids >= 0).sum(1) < 2] = '独立观测不足'
        return X, ids, score, state

    def construct(self, seeds, radius, min_views, min_frames, chunk=512):
        """保留所有候选的支持计数与求解状态，不把点数或残差当作身份真值。"""
        if min_views < 2 or min_frames < 2 or radius <= 0:
            raise ValueError('物理点须由多视图和跨时刻观测确认')
        states = np.empty(len(seeds), dtype='U10')
        sizes = np.empty(len(seeds), int)
        candidates = []
        for offset in range(0, len(seeds), chunk):
            batch = seeds[offset:offset+chunk]
            idx = np.arange(len(batch))+offset
            ids, _ = self.obs(batch, radius)
            counts = (ids >= 0).sum(1)
            states[idx] = '初始观测不足'
            sizes[idx] = counts
            sel = counts >= min_views
            if not sel.any():
                continue
            X, links, reward, status = self.mode(batch[sel], radius)
            loc = idx[sel]
            states[loc] = status
            el = (links >= 0).reshape(len(loc), len(self.frames), len(self.T))
            sizes[loc] = el.sum((1, 2))
            correct = status == '收敛'
            enough = ((sizes[loc] >= min_views) & (el.any(2).sum(1) >= min_frames)
                      & (el.any(1).sum(1) >= 2))
            states[loc[correct & ~enough]] = '重复观测不足'
            good = correct & enough
            if np.any(good):
                candidates.append((loc[good], X[good], links[good], reward[good]))
        if not candidates:
            raise ValueError('当前独立观测未形成任何跨机跨时刻建图点')
        loc, X, links, gain = [np.concatenate(a) for a in zip(*candidates)]
        selected = select_disjoint(links, gain)
        states[loc] = '测量冲突'
        states[loc[selected]] = '入选建图'
        ids = links[selected].reshape(len(selected), len(self.frames), len(self.T)).transpose(1, 2, 0)
        used = ids >= 0
        obs = np.full(ids.shape+(2,), np.nan)
        obs[used] = self.pool.xy[ids[used]]
        ids[used] = self.pool.candidate_id[ids[used]]
        return dict(body=X[selected], ids=ids, obs=obs, reward=gain[selected],
                    source=loc[selected], states=states, support=sizes)
