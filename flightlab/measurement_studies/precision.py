"""不依赖生成端的误差传播与重复抽样。数值量测只用于方法验证，不向求解器供给。"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2, binomtest
from scipy.special import ndtr

from design import CAMERAS, POINTS, TARGET, NOISE, FOCAL
from geometry import rig, information, jacobian, pose_observable


def rays_to_pose(center, axes, uv, p):
    """最小化三维点到多条直线的垂距，再用保向正交配准求机体位姿。"""
    if len(center) < 2 or len(p) < 3 or np.linalg.matrix_rank(p - p[0]) < 2:
        raise ValueError("独立交会或姿态不可观测")
    a = np.concatenate([uv / FOCAL, np.ones((*uv.shape[:-1], 1))], axis=-1)
    a = np.einsum("ncpi,cij->ncpj", a, axes)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    # 叉积的模等于点到射线所在直线的距离。直接做 QR，避免小夹角下形成病态正规方程。
    m = np.cross(a[..., None, :], np.eye(3)).transpose(0, 2, 1, 3, 4)
    rhs = (m @ center[:, :, None]).reshape(len(uv), len(p), -1, 1)
    q, r = np.linalg.qr(m.reshape(len(uv), len(p), -1, 3))
    points = np.linalg.solve(r, q.swapaxes(-1,-2) @ rhs)[..., 0]
    front = np.all(((points[:, None] - center[:, None]) * a).sum(axis=-1) > 0, axis=(1, 2))
    mean = points.mean(axis=1)
    cross = (points - mean[:, None]).transpose(0, 2, 1) @ (p - p.mean(axis=0))
    u, _, vt = np.linalg.svd(cross)
    u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
    r = u @ vt
    t = mean - r @ p.mean(axis=0)
    return np.column_stack([t - TARGET, Rotation.from_matrix(r).as_rotvec()]), front


def reference_uv(centers, axes, points):
    q = np.einsum("cji,cpi->cpj", axes, TARGET + points - centers[:, None])
    if np.any(q[..., 2] <= 0):
        raise ValueError("标记不在相机前方")
    return FOCAL * q[..., :2] / q[..., 2:]


def propagated(c, axes, p):
    """将独立像素噪声传播到三维平移和旋转向量。量测雅可比采用解析微分并在无噪声处对称差分核对。"""
    uv = reference_uv(c, axes, p)
    size, h = uv.size, 1.e-3
    delta = np.eye(size).reshape(size, *uv.shape) * h
    err, valid = rays_to_pose(c, axes, np.concatenate([uv[None], uv+delta, uv-delta]), p)
    if not valid.all() or np.linalg.norm(err[0]) > 1.e-9:
        raise ArithmeticError("无噪声交会未通过")
    numeric = (err[1:1+size] - err[1+size:]).T / (2*h)
    # 微分每点的垂距最小条件。右边仅为所在相机的横向偏移，不同点互不耦合。
    rays = TARGET + p - c[:,None]
    directions = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    proj = np.eye(3) - directions[..., None] * directions[..., None, :]
    depths = np.einsum("cpi,ci->cp", rays, axes[:,2])
    rhs = (proj @ axes[:,None,:2].swapaxes(-1,-2)) * (depths/FOCAL)[...,None,None]
    point_gain = np.linalg.solve(proj.sum(axis=0), rhs.transpose(1,2,0,3).reshape(len(p),3,-1))
    # 对无噪声刚体配准微分，用三维等权最小二乘消去所有独立点的微扰。
    A = np.concatenate([np.broadcast_to(np.eye(3),(len(p),3,3)),
                        np.cross(p[:,None,:], np.eye(3))],axis=-1).reshape(-1,6)
    Q, R = np.linalg.qr(A)
    rigid = np.linalg.solve(R,Q.T).reshape(6,len(p),3)
    gain = np.einsum("api,picj->acpj",rigid,point_gain.reshape(len(p),3,len(c),2)).reshape(6,-1)
    numeric_error = float(np.max(np.abs(numeric-gain)))
    if numeric_error > 1e-6:
        raise ArithmeticError(f"解析增益与数值反算不一致 {numeric_error}")
    # 量测对位姿的解析雅可比与独立反算的一阶增益相乘应为单位矩阵。
    j = jacobian(c, axes, p, TARGET, FOCAL).reshape(-1, 6)
    err_inv = float(np.max(np.abs(gain @ j - np.eye(6))))
    if err_inv > 1e-9:
        raise ArithmeticError(f"一阶反演不一致 {err_inv}")
    return NOISE**2 * gain @ gain.T, float(np.linalg.norm(err[0])), err_inv, numeric_error


def summary(x):
    return dict(n=len(x), median=float(np.median(x)), p95=float(np.percentile(x, 95)),
                maximum=float(np.max(x)), rms=float(np.sqrt(np.mean(x*x))))


def coverage(err, cov, valid):
    d2 = np.einsum("ni,ij,nj->n", err, np.linalg.inv(cov), err)
    inside = (d2 <= chi2.ppf(.95, err.shape[1])) & valid
    hits = int(inside.sum())
    ci = binomtest(hits, len(err)).proportion_ci(confidence_level=.95, method="exact")
    return dict(covered=hits, total=len(err), rate=hits/len(err),
                exact_ci95=[float(ci.low), float(ci.high)]), d2


def replicate(path, c, p, count, seed, delay_us=0., speed=0., yaw_deg=0.):
    if not pose_observable(c, p + TARGET):
        return dict(status="unobservable", trials=0)
    c, axes = rig(c, TARGET)
    cov, e0, check, diff = propagated(c, axes, p)
    uv = reference_uv(c, axes, p)
    delayed = p + np.array([speed*delay_us*1e-6, 0, 0])
    drift = Rotation.from_euler("y", yaw_deg, degrees=True).as_matrix()
    uv[1] = reference_uv(c[1:2], drift @ axes[1:2], delayed)[0]
    noise = np.random.default_rng(seed).normal(0, NOISE, (count, *uv.shape))
    errors, valid = rays_to_pose(c, axes, uv + noise, p)
    pos, dpos = coverage(errors[:, :3], cov[:3,:3], valid)
    att, datt = coverage(errors[:, 3:], cov[3:,3:], valid)
    joint, dall = coverage(errors, cov, valid)
    # 原始观测、失败标志、误差和统计量全部留档。区间采用预先假定的独立像素噪声。
    with Path(path).open("xb") as stream:
        np.savez(stream, uv=uv+noise, valid=valid, errors=errors, cov=cov,
                 d2_position=dpos, d2_attitude=datt, d2_joint=dall, centers=c, axes=axes, points=p)
    return dict(status="computed", trials=count, seed=seed, failed=int((~valid).sum()),
                delay_us=delay_us, speed_mps=speed, yaw_deg=yaw_deg,
                zero_error=e0, gain_check=check, numeric_error=diff, position_mm=summary(1000*np.linalg.norm(errors[:,:3],axis=1)),
                attitude_deg=summary(np.degrees(np.linalg.norm(errors[:,3:],axis=1))),
                position_coverage=pos, attitude_coverage=att, joint_coverage=joint,
                predicted_position_rms_mm=1000*float(np.sqrt(np.trace(cov[:3,:3]))),
                predicted_angle_rms_deg=float(np.degrees(np.sqrt(np.trace(cov[3:,3:])))))


def fault_study(path, count=1024):
    """线性化冗余观测的分组检验。每次用全量数据拟合，逐相机检验可解释的残差能量。"""
    c, a = rig(CAMERAS[:4], TARGET)
    j = jacobian(c, a, POINTS, TARGET, FOCAL)
    _, gain = information(j, NOISE)
    flat = j.reshape(-1, 6)
    residual = np.eye(len(flat)) - flat @ gain
    # 同一批噪声配对比较，位姿未知量在零假设与备择中同时消去。
    base = np.random.default_rng(615).normal(0, NOISE, (count, *j.shape[:3]))
    nominal = reference_uv(c, a, POINTS)
    report = {}
    archive = {}
    for name, kind, value in [("clean", "clean", 0.), ("outlier", "outlier", 6.),
                              ("yaw_small", "yaw", .002), ("yaw", "yaw", .04)]:
        data = base.copy()
        if kind == "yaw":
            drift = Rotation.from_euler("y", value, degrees=True).as_matrix()
            data[:, 1] += reference_uv(c[1:2], drift @ a[1:2], POINTS)[0] - nominal[1]
        if kind == "outlier":
            data[:, 1, 0, 1] += value
        z = data.reshape(count, -1)/NOISE
        res = z @ residual.T
        chi = []
        prob = []
        for i in range(len(c)):
            # 检验某机所有像素分量是否有偏，投影后的列空间秩给自由度。
            rows = np.arange(len(flat)).reshape(len(c), -1)[i]
            block = residual[:, rows]
            q, s, _ = np.linalg.svd(block, full_matrices=False)
            dof = np.linalg.matrix_rank(block)
            stat = np.square(res @ q[:, :dof]).sum(axis=1)
            chi.append(stat)
            prob.append(chi2.sf(stat, dof))
        prob = np.array(prob).T
        flags = prob < .01 / len(c)
        alarm = flags.any(axis=1)
        ranked = prob.argmin(axis=1)
        archive[name+"_pixels"] = data
        archive[name+"_p"] = prob
        archive[name+"_flags"] = flags
        archive[name+"_score"] = np.array(chi).T
        report[name] = dict(n=count, kind=kind, injected_value=value,
                            any_alarm=int(alarm.sum()), flags_per_camera=flags.sum(axis=0).tolist(),
                            unique_true_only=int((flags[:,1] & (flags.sum(axis=1)==1)).sum()) if kind!="clean" else None,
                            first_true=int(((ranked==1) & alarm).sum()) if kind!="clean" else None)
    with Path(path).open("xb") as stream:
        np.savez(stream, **archive)
    return report


def motion():
    """沿一个图像轴对移动点扩散函数作时间和像素积分，比较曝光中点与质心。"""
    rules = [np.polynomial.legendre.leggauss(k) for k in (8, 16)]
    result = []
    pix = np.arange(-64, 65)
    for speed in (0., 5., 20., 100.):
        for duration_ms in (.2, 1., 4.):
            for accel in (0., 200.):
                for sigma in (.25, .8):
                    for phase in (0., .25, .5, .75):
                        T = duration_ms/1000.
                        scale = float(FOCAL / TARGET[2])
                        pieces = max(1, int(np.ceil((speed + accel*T/2)*T*scale/sigma)))
                        areas = []
                        for x, w in rules:
                            t = T*((np.arange(pieces)[:,None] + (x+1)/2)/pieces - .5).ravel()
                            center = phase + scale*(speed*t + accel*t*t/2)
                            z = pix[None] - center[:,None]
                            weights = np.tile(w/(2*pieces), pieces)
                            areas.append(weights @ (ndtr((z+.5)/sigma)-ndtr((z-.5)/sigma)))
                        area = areas[1]
                        if abs(1-area.sum()) > 1e-11 or np.max(abs(area-areas[0])) > 1e-11:
                            raise ArithmeticError("积分窗口能量不足或两阶求积不一致")
                        truth = scale*accel*T*T/24
                        measured = float(pix@area / area.sum()) - phase
                        result.append(dict(speed_mps=speed, exposure_ms=duration_ms, acceleration_mps2=accel,
                                           psf_sigma_px=sigma, phase=phase, span_px=speed*T*scale,
                                           continuous_bias_px=truth, measured_bias_px=measured,
                                           sampling_bias_px=measured-truth))
    return result
