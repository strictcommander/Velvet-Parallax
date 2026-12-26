"""统一用黑点的像素测量建立位姿假设。初值不作为帧输出，投影不充当被观测的黑点。"""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from black_link import view
from black_chains import isolated, temporal
from black_data import holdout
from rigid_bundle import RigidBundle
from verify_geometry import triangulate
from rigid_bundle import align


def camera_to_world(rvec, tvec, extrinsic):
    rotation = Rotation.from_rotvec(np.asarray(rvec).reshape(3)).as_matrix()
    t = np.asarray(tvec).reshape(3)-extrinsic[:, 3]
    return extrinsic[:, :3].T @ np.column_stack((rotation, t))


def camera_proposals(T, P, k, body, index, xy, pixel):
    """仅从一台相机的实测身份对应生成假设，平面点保留多解。"""
    if len(index) < 4:
        return []
    X = np.ascontiguousarray(body[index], dtype=float)
    uv = np.ascontiguousarray(xy, dtype=float)
    f, g, x, y, *dist = P[k]
    K = np.array([[f,0,x],[0,g,y],[0,0,1.]])
    distortion = np.array(dist, dtype=float)
    if np.linalg.matrix_rank(X-X.mean(0)) < 2:
        return []
    ok, r, t, keep = cv2.solvePnPRansac(X, uv, K, distortion, iterationsCount=500,
             reprojectionError=float(pixel), confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or keep is None or len(keep) < 4:
        return []
    proposals = [camera_to_world(r, t, T[k])]
    good = np.asarray(keep, int).ravel()
    data = X[good]
    if np.linalg.matrix_rank(data-data.mean(0)) < 2:
        return []
    # SQPnP 的定义域是去畸变归一化坐标总方差至少 1e-5（OpenCV 5.0 sqpnp.cpp）。
    # EPNP 与 SQPnP 是独立候选。后者无定义时不调用，所有原始测量仍参与统一几何评分。
    rays = cv2.undistortPoints(uv[good, None, :], K, distortion).reshape(-1, 2)
    if not np.isfinite(rays).all():
        raise ValueError("归一化射线出现非有限值")
    if np.var(rays, axis=0).sum() >= 1e-5:
        fits = cv2.solvePnPGeneric(data, uv[good], K, distortion, flags=cv2.SOLVEPNP_SQPNP)
        for rv, tv in zip(fits[1], fits[2]):
            proposals.append(camera_to_world(rv, tv, T[k]))
    return [H for H in proposals if np.isfinite(H).all()]


def forward(older, last):
    """匀角速度和匀平移的搜索初值。不用于解算约束、插值或补写缺测帧。"""
    from rigid_bundle import ensure_rotation
    a, b = older[:, :3], last[:, :3]
    ensure_rotation(np.stack((a, b)))
    # 每次乘法在单位四元数上完成。直接连乘矩阵并将转置当逆会递推放大舍入误差。
    q, p = Rotation.from_matrix(a), Rotation.from_matrix(b)
    R = (p * q.inv() * p).as_matrix()
    return np.column_stack((R, 2*last[:, 3]-older[:, 3]))


def reobserve(pool, frame, previous, cameras, P, mask):
    """以相邻两时刻的暗点邻域结构独立传播标签，只使用同机原始测量。"""
    t = previous['frame']
    if abs(frame-t) != 1 or holdout(frame) != holdout(t):
        raise ValueError('身份延续必须逐相邻帧计算')
    pairs = np.full_like(previous['ids'], -1)
    obs = np.full_like(previous['obs'], np.nan)
    for k in cameras:
        left = isolated(pool, pool.select(t, cameras=(k,), mask=mask))
        right = isolated(pool, pool.select(frame, cameras=(k,), mask=mask))
        if min(len(left), len(right)) < 4:
            continue
        i, j, _ = temporal(view(pool.xy[left], P[k]), view(pool.xy[right], P[k]))
        _, identity, match = np.intersect1d(previous['ids'][k], pool.candidate_id[left[i]],
                                           return_indices=True)
        nxt = right[j[match]]
        pairs[k, identity] = pool.candidate_id[nxt]
        obs[k, identity] = pool.xy[nxt]
    return pairs, obs


def proposals_from_labels(body, T, P, obs, cameras, tolerance):
    """利用识别出的身份对应求单机和多机初值。"""
    proposed = []
    for k in cameras:
        ids = np.flatnonzero(np.isfinite(obs[k, :, 0]))
        proposed.extend(camera_proposals(T, P, k, body, ids, obs[k, ids], tolerance))
    if len(cameras) > 1:
        xyz = triangulate(obs.swapaxes(0, 1), T, P)['xyz']
        good = np.isfinite(xyz[:, 0])
        X, Y = body[good], xyz[good]
        if len(X) >= 3 and np.linalg.matrix_rank((X-X.mean(0)).T @ (Y-Y.mean(0))) >= 2:
            proposed.append(align(X, Y))
    return proposed


def same_pose(views, body, best, other, variance):
    """在六自由度最小二乘的局部信息矩阵上区分数值重复解和不同运动模式。"""
    from scipy.stats import chi2
    h = best['pose']
    q = other['pose']
    a = Rotation.from_matrix(q[:, :3] @ h[:, :3].T).as_rotvec()
    d = np.r_[a, q[:, 3]-h[:, 3]]
    model = RigidBundle(views.T, views.P, best['obs'][None])
    J = model.terms(body, h[None], True)[3].reshape(-1, 6)
    if np.linalg.matrix_rank(J) < 6:
        return False
    return float(np.sum((J @ d)**2)) <= variance*chi2.ppf(.99, 6)


def same_profile(views, body, a, b, variance):
    """两解互换位姿，保留每边全部原始身份，比较非线性同一似然的损失增量。

    使用六自由度局部似然比的 99% 参考分位。它只识别在本模型下无法区分的模式，
    不作为姿态准确概率。每一侧都须可观、正深度，并分别符合代价范围。
    """
    from scipy.stats import chi2
    limit = variance*chi2.ppf(.99, 6)
    for primary, other in ((a,b),(b,a)):
        model = RigidBundle(views.T, views.P, primary['obs'][None], scale=np.sqrt(variance))
        value, _, _, J, _ = model.terms(body, primary['pose'][None], True)
        if np.linalg.matrix_rank(J.reshape(-1, 6)) < 6:
            return False
        swapped = model.terms(body, other['pose'][None])
        if not np.isfinite(swapped) or swapped-value > limit:
            return False
    return True


def solve_hypotheses(views, body, hypotheses, radius, minimum, margin, variance=1., profile=False):
    """观测代价决定候选优先级，等价身份合并，代价接近而身份不同则明确拒绝。"""
    if minimum < 3 or margin < 0 or radius <= 0:
        raise ValueError('身份数、代价间隔或观测半径设置错误')
    if not len(hypotheses):
        return dict(status='没有独立定位初值', tested=0)
    H = np.asarray(hypotheses)
    if H.shape != (len(H), 3, 4) or not np.isfinite(H).all():
        raise ValueError('位姿初值必须有限')
    score = views.lower_bound(body, H, radius)
    order = np.argsort(score, kind='stable')
    found = []
    tested = 0
    for i in order:
        if not np.isfinite(score[i]):
            continue
        tested += 1
        fit = views.refine(body, H[i], radius)
        if 'pose' not in fit or fit['n'] < minimum:
            continue
        found.append(fit)
    if not found:
        return dict(status='无收敛且身份充分的解', tested=tested)
    best, *others = sorted(found, key=lambda f:f['score'])
    gap = np.inf
    ambiguous = np.zeros_like(best['ids'], bool)
    equivalent = same_profile if profile else same_pose
    for alt in others:
        gap = alt['score']-best['score']
        if gap > margin:
            break
        if not equivalent(views, body, best, alt, variance):
            return dict(status='存在竞争的位姿解', tested=tested, gap=gap)
        # 位姿一致并不表示身份没有分歧。保留获胜解上的全部误差，另列有争议的对应。
        ambiguous |= best['ids'] != alt['ids']
        gap = np.inf
    best.update(tested=tested, gap=gap, alternatives=len(others), ambiguous=ambiguous)
    return best
