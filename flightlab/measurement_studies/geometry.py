"""机体坐标、独立投影核验和无先验交会的几何条件。长度统一用米。"""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def finite(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"需要形状为 {shape} 的有限实数数组")
    return a.astype(float)


def so3(value):
    a = finite(value, (3, 3))
    if np.linalg.norm(a.T @ a - np.eye(3)) > 1e-9 or np.linalg.det(a) <= 0:
        raise ValueError("坐标变换必须是右手正交旋转")
    return a


def unit(a):
    length = np.linalg.norm(a)
    if length == 0:
        raise ValueError("方向向量为零")
    return a / length


def aircraft_axes(nose, tail, left, right):
    """返回翼尖中点和机体系到测量系的变换。四个有标签基准均由独立测量提供。"""
    n, t, l, r = (finite(x, (3,)) for x in (nose, tail, left, right))
    x = unit(n - t)
    span = r - l
    if np.linalg.matrix_rank([x, span]) < 2:
        raise ValueError("展向和纵轴不能共线")
    z = unit(np.cross(x, span))
    y = np.cross(z, x)
    return (l + r) / 2, so3(np.column_stack((x, y, z)))


def compose_body(R_wm, t_wm, origin_m, R_mb):
    """m 表示任意标记系。缺少 m 到机体的独立标定时不得声称测得机头方向。"""
    r = so3(R_wm)
    return r @ so3(R_mb), r @ finite(origin_m, (3,)) + finite(t_wm, (3,))


def camera(c):
    k, d = finite(c["K"], (3, 3)), finite(c["dist"], (5,))
    r, t = so3(c["R_cw"]), finite(c["t_cw_m"], (3,))
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.array_equal(
            [k[0, 1], k[1, 0], *k[2]], [0, 0, 0, 0, 1]):
        raise ValueError("仅支持无斜切的正焦距内参")
    return k, d, r, t


def verify_projection(c, xyz):
    """两条核验路线分别用库函数和复平面畸变方程，无生成端依赖。"""
    k, d, r, t = camera(c)
    a = finite(xyz, (len(xyz), 3))
    q = a @ r.T + t
    front = q[:, 2] > 0
    uv = np.full((len(a), 2), np.nan)
    if not front.any():
        return uv, q[:, 2], 0.
    z = (q[front, 0] + 1j * q[front, 1]) / q[front, 2]
    s = abs(z)**2
    tangential = d[3] + 1j * d[2]
    distorted = z * (1 + s*(d[0] + s*(d[1] + s*d[4])))
    distorted += s * tangential + 2 * z * (tangential.conjugate() * z).real
    uv[front] = np.column_stack([distorted.real, distorted.imag]) * k.diagonal()[:2] + k[:2, 2]
    # 使用原始相机矩阵供 OpenCV 转旋转向量，不复用上述归一化点。
    ref = cv2.projectPoints(a[front], cv2.Rodrigues(r)[0], t, k, d)[0].reshape(-1, 2)
    delta = np.linalg.norm(uv[front] - ref, axis=1)
    if not np.isfinite(delta).all():
        raise ArithmeticError("非有限投影")
    return uv, q[:, 2], float(delta.max())


def rig(centers, target):
    """构造面向目标的虚拟量测几何，只用于信息矩阵分析。"""
    rotations = []
    for eye in centers:
        fwd = unit(target - eye)
        right = unit(np.cross([0, 1, 0], fwd))
        rotations.append([right, np.cross(fwd, right), fwd])
    return np.array(centers), np.array(rotations)


def jacobian(centers, axes, offsets, origin, focal):
    """局部参数为世界平移和绕机体原点的世界系微转角，行序为相机、点、像素轴。"""
    x = (origin - centers)[:, None, :] + offsets
    q = np.einsum("cij,cnj->cni", axes, x)
    if np.any(q[..., 2] <= 0):
        raise ValueError("设计点在相机后方")
    u = q[..., :2] / q[..., 2:]
    jt = focal * (axes[:, None, :2] - u[..., None] * axes[:, None, 2:]) / q[..., 2:, None]
    jr = np.cross(offsets[None, :, None, :], jt)
    return np.concatenate([jt, jr], axis=-1)


def information(j, sigma_px):
    """满秩时返回线性化协方差、局部增益。秩亏直接报告不可解。"""
    if sigma_px <= 0 or not np.isfinite(sigma_px):
        raise ValueError("标准差必须大于零")
    a = j.reshape(-1, 6)
    if len(a) < 6 or np.linalg.matrix_rank(a) < 6:
        return None
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    gain = (vt.T / s) @ u.T
    return (sigma_px**2) * gain @ gain.T, gain


def finite_difference(centers, axes, offsets, origin, focal):
    """用每机 OpenCV 的完整透视投影对解析导数做中心差分核验。"""
    k = np.diag([float(focal), float(focal), 1.])
    def observe(delta):
        p = Rotation.from_rotvec(delta[3:]).apply(offsets) + origin + delta[:3]
        return np.stack([cv2.projectPoints(p, cv2.Rodrigues(a)[0], -a @ c, k, None)[0]
                         for c, a in zip(centers, axes)]).ravel()
    step = 1e-5
    return np.column_stack([(observe(d) - observe(-d)) / (2*step) for d in step*np.eye(6)])


def independent_points(centers, xyz):
    """已知对应的无先验独立交会条件，不能把单机模型约束当成双机交会。"""
    if len(centers) < 2:
        return np.zeros(len(xyz), dtype=bool)
    return np.linalg.matrix_rank(xyz[:, None, :] - centers) >= 2


def pose_observable(centers, xyz):
    usable = independent_points(centers, xyz)
    subset = xyz[usable]
    return bool(len(subset) >= 3 and np.linalg.matrix_rank(subset - subset[0]) >= 2)
