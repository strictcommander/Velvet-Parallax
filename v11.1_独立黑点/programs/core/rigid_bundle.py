"""只使用已识别暗斑的相机观测拟合刚体，不加入时间先验。"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from calib_optics import distortion, camera_frame, cross_product, sum_groups


def align(x, y):
    """给定至少三个非共线同名点，求从 x 至 y 的保向刚体变换，可批量。"""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    if x.shape[-2] < 3 or x.shape[-1] != 3:
        raise ValueError('刚体对齐至少需要三个三维点')
    a = x.mean(axis=-2, keepdims=True)
    b = y.mean(axis=-2, keepdims=True)
    u, s, v = np.linalg.svd((y-b).swapaxes(-1, -2) @ (x-a))
    if (s[..., 1] <= np.finfo(float).eps * max(x.shape[-2:]) * s[..., 0]).any():
        raise ValueError('共线点不能确定三维旋转')
    u[..., :, -1] *= np.linalg.det(u @ v)[..., None]
    R = u @ v
    t = b.swapaxes(-1, -2) - R @ a.swapaxes(-1, -2)
    return np.concatenate((R, t), axis=-1)


def ensure_rotation(R):
    """旋转必须保持刚体距离和右手性。不可在输出端正交化掩盖求解错误。"""
    if R.shape[-2:] != (3, 3) or not np.isfinite(R).all():
        raise ValueError('旋转矩阵输入有误')
    gram = R @ np.swapaxes(R, -1, -2)
    if np.any(np.abs(gram-np.eye(3)) > 1.e-9) or np.any(np.abs(np.linalg.det(R)-1.) > 1.e-9):
        raise ValueError('输入不是正交的右手旋转矩阵')


def transform(pose, body):
    return np.einsum('...ij,...mj->...mi', pose[..., :3], body) + pose[..., 3][..., None, :]


def independent_frame(body, pose, origin_id, axis_id, plane_id):
    """显式用三个黑点定义坐标轴，避免把任意主方向称作飞机的真实机头。"""
    O, A, B = body[[origin_id, axis_id, plane_id]]
    ex = A-O
    ez = np.cross(ex, B-O)
    if np.linalg.norm(ez) <= np.finfo(float).eps * np.linalg.norm(ex) * np.linalg.norm(B-O):
        raise ValueError('定义机体坐标的三点共线')
    ex /= np.linalg.norm(ex)
    ez /= np.linalg.norm(ez)
    basis = np.array([ex, np.cross(ez, ex), ez]).T
    old = pose.copy()
    out = np.empty_like(old)
    out[..., :3] = old[..., :3] @ basis
    out[..., 3] = (old[..., :3] @ O[..., None]).squeeze(-1) + old[..., 3]
    centered = (body-O) @ basis
    return centered, out


def loss2(d2, scale):
    if scale is None:
        return d2, np.ones_like(d2)
    q = np.sqrt(1 + d2 / scale**2)
    return 2*d2/(q+1), 1/q


class RigidBundle:
    """旋转在当前解的切空间更新。结构和位姿共同拟合时固定一帧消除六维规范自由度。"""
    def __init__(self, T, P, obs, *, scale=None):
        camera_frame(T, P)
        self.T, self.P = np.asarray(T, float), np.asarray(P, float)
        obs = np.asarray(obs, float)
        if obs.ndim != 4 or obs.shape[1::2] != (len(T), 2):
            raise ValueError('坐标次序应为帧、相机、暗斑身份、像素分量')
        if np.any(np.isinf(obs)) or np.any(np.isnan(obs[..., 0]) != np.isnan(obs[..., 1])):
            raise ValueError('像素的两个分量必须同时有效或同时缺失')
        self.frames, _, self.points, _ = obs.shape
        self.n, self.m = self.frames, self.points
        self.f, self.c, self.b = np.where(np.isfinite(obs[..., 0]))
        self.measured = obs[self.f, self.c, self.b]
        self.edges = np.isfinite(obs[..., 0]).any(1)
        if not self.n or not self.m or (self.edges.sum(1) < 3).any():
            raise ValueError('每个待解位姿至少需要三个黑点身份')
        if scale is not None and not scale > 0:
            raise ValueError('光度中心尺度必须为正')
        self.scale = scale
        self.C = self.T[self.c, :, :3]
        self.offset = self.T[self.c, :, 3]
        self.lens = self.P[self.c]

    def terms(self, body, pose, linearize=False):
        rot = pose[self.f, :, :3]
        r = (rot @ body[self.b, :, None])[..., 0]
        x = r + pose[self.f, :, 3]
        y = (self.C @ x[..., None])[..., 0] + self.offset
        if np.any(y[:, 2] <= 0):
            if linearize:
                raise ValueError('初始空间点落在相机后方')
            return np.inf
        if linearize:
            uv, G, _ = distortion(y, self.lens, True)
        else:
            uv = distortion(y, self.lens)
        e = uv - self.measured
        cost, weight = loss2((e*e).sum(1), self.scale)
        if not linearize:
            return float(cost.sum())
        J = G @ self.C
        A = np.concatenate((-J @ cross_product(r), J), axis=-1)
        B = J @ rot
        return float(cost.sum()), e, weight, A, B

    def blocks(self, body, pose, fixed):
        cost, e, weight, A, B = self.terms(body, pose, True)
        F = A.transpose(0, 2, 1) * weight[:, None, None]
        U = sum_groups(F @ A, self.f, self.n)
        a = sum_groups((F @ e[..., None])[..., 0], self.f, self.n)
        if fixed is None:
            return cost, U, a, None, None, None
        G = B.transpose(0, 2, 1) * weight[:, None, None]
        v = sum_groups(G @ B, self.b, self.m)
        b = sum_groups((G @ e[..., None])[..., 0], self.b, self.m)
        W = np.zeros((self.n, 6, self.m, 3))
        np.add.at(W.transpose(0, 2, 1, 3), (self.f, self.b), F @ B)
        W[fixed] = 0
        a[fixed] = 0
        return cost, U, a, v, b.ravel(), W.reshape(self.n, 6, -1)

    @staticmethod
    def step(U, a, v, b, W, damping):
        # 消去数量较多的帧位姿，只对黑点结构形成稠密舒尔补矩阵。
        diag = np.arange(6)
        M = U.copy()
        M[:, diag, diag] *= 1 + damping
        if W is None:
            return -np.linalg.solve(M, a[..., None])[..., 0], None
        z = np.linalg.solve(M, np.concatenate((a[..., None], W), axis=-1))
        ua, uw = z[:, :, 0], z[:, :, 1:]
        k = b.size
        wm = W.reshape(-1, k).T
        S = -(wm @ uw.reshape(-1, k))
        ii = np.arange(k//3)
        S.reshape(-1, 3, k//3, 3)[ii, :, ii, :] += v
        S[np.diag_indices(k)] += damping * np.diagonal(v, axis1=1, axis2=2).ravel()
        dx = np.linalg.solve(S, wm @ ua.ravel()-b)
        return -ua-uw@dx, dx.reshape(-1, 3)

    def solve(self, body, pose, fixed=None, max_iter=40, tol=1e-9):
        """fixed=None 时结构固定，仅解位姿。传入参考帧序号时结构未知。"""
        X, H = np.array(body, float, copy=True), np.array(pose, float, copy=True)
        if H.shape != (self.n, 3, 4) or X.shape != (self.m, 3):
            raise ValueError('结构或位姿与观测维度不符')
        if not np.isfinite(H).all() or not np.isfinite(X).all():
            raise ValueError('只向求解器传入有可观测初始化的连通分量')
        ensure_rotation(H[:, :, :3])
        if fixed is not None:
            if not 0 <= fixed < self.n:
                raise ValueError('锚定序号超出范围')
            edge = csr_matrix(self.edges, dtype=np.int32)
            if connected_components(edge.T @ edge, directed=False, return_labels=False) != 1:
                raise ValueError('同一结构中存在不相连的黑点集合')
        damp = 1e-3
        trace = []
        status = '达到迭代上限'
        for _ in range(max_iter):
            cost, U, a, v, b, W = self.blocks(X, H, fixed)
            if not trace:
                trace.append(cost)
            if np.any(np.linalg.matrix_rank(U) != 6):
                raise ValueError('存在不可观测位姿，须保留未解状态')
            if fixed is not None and np.any(np.linalg.matrix_rank(v) != 3):
                raise ValueError('存在不可观测的黑点深度')
            if cost <= np.finfo(float).eps * len(self.f):
                status = '数值精度'
                break
            accepted = False
            for _ in range(14):
                dh, dx = self.step(U, a, v, b, W, damp)
                Y = X if dx is None else X+dx
                L = H.copy()
                L[:, :, :3] = Rotation.from_rotvec(dh[:, :3]).as_matrix() @ H[:, :, :3]
                L[:, :, 3] += dh[:, 3:]
                new = self.terms(Y, L)
                if np.isfinite(new) and new <= cost:
                    H, X = L, Y
                    trace.append(new)
                    damp = max(damp/3, 1e-12)
                    accepted = True
                    break
                damp *= 10
            if not accepted:
                status = '无下降步'
                break
            if cost-new <= tol * max(cost, np.finfo(float).eps):
                status = '相对代价收敛'
                break
        ensure_rotation(H[:, :, :3])
        return X, H, dict(status=status, cost=trace, observations=len(self.f),
                          fixed=fixed, scale=self.scale)
