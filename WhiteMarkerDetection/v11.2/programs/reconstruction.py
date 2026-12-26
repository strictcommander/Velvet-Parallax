"""逐点原始像素的三角测量。不使用历史轨迹、跨点刚体拟合或插值。"""
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import json
import numpy as np
from scipy.optimize import least_squares
import cv2

ZONE = timezone(timedelta(hours=8))


def now():
    return datetime.now(ZONE).isoformat(timespec='microseconds')


def save(path, data):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


@dataclass
class Calibration:
    cameras: tuple
    T: np.ndarray
    K: np.ndarray
    d: np.ndarray
    size: tuple

    def compact(self):
        # 统一保存完整 OpenCV 顺序，避免后续阶段静默遗漏切向畸变。
        if len(self.cameras) != 4 or not np.array_equal(self.K[:, 0, 0], self.K[:, 1, 1]):
            raise ValueError('需要等焦距四机标定')
        if self.d.shape != (4, 5) or np.any(self.d[:, 4] != 0):
            raise ValueError('本版使用双径向和双切向参数')
        return self.T, np.column_stack((self.K[:, 0, 0], self.K[:, 1, 1], self.K[:, :2, 2], self.d))


def calibration(path, cameras):
    cfg = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not set(cameras).issubset(cfg) or len(set(cameras)) != len(cameras):
        raise ValueError('相机清单与标定不一致')
    projections, intrinsics, distortion, sizes, scales = [], [], [], [], []
    for cam in cameras:
        row = cfg[cam]
        R, t, K, d = (np.asarray(row[k], dtype=float) for k in ('R', 't', 'K', 'distortion_opencv'))
        scale = float(row['meters_per_unit'])
        if R.shape != (3, 3) or t.shape != (3,) or K.shape != (3, 3) or d.shape not in ((4,), (5,)):
            raise ValueError('相机字段尺寸异常 ' + cam)
        if not all(np.isfinite(v).all() for v in (R, t, K, d, scale)) or scale <= 0:
            raise ValueError('非有限相机参数或无效比例 ' + cam)
        if not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-7) or np.linalg.det(R) <= 0:
            raise ValueError('无效旋转 ' + cam)
        if min(K[0, 0], K[1, 1]) <= 0 or K[0, 1] or K[1, 0] or not np.array_equal(K[2], [0, 0, 1]):
            raise ValueError('不支持的投影模型 ' + cam)
        size = (int(row['width']), int(row['height']))
        if min(size) <= 0:
            raise ValueError('无效原图尺寸')
        intrinsics.append(K)
        projections.append(np.column_stack((R, t * scale)))
        distortion.append(np.pad(d, (0, 5 - len(d))))
        sizes.append(size)
        scales.append(scale)
    if len(set(scales)) != 1:
        raise ValueError('相机长度单位不一致')
    return Calibration(tuple(cameras), np.array(projections), np.array(intrinsics),
                       np.array(distortion), tuple(sizes))


def project(X, T, K, d):
    Y = T[:, :, :3] @ X + T[:, :, 3]
    z = Y[:, 2]
    x, y = (Y[:, :2] / z[:, None]).T
    k1, k2, p1, p2, k3 = d.T
    r2 = x*x + y*y
    radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
    u = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    v = y*radial + 2*p2*x*y + p1*(r2 + 2*y*y)
    return np.column_stack((K[:, 0, 0]*u + K[:, 0, 2], K[:, 1, 1]*v + K[:, 1, 2])), z


def triangulate(xy, T, K, d):
    # 观测为零基左上角像素，外参为米制世界到相机。所有可用视角均参加等权重最小二乘。
    if len(xy) < 2:
        return '单视角深度不可观测' if len(xy) else '无观测', None, None
    rays = np.stack([cv2.undistortPoints(np.array([[p]], dtype=float), k, a,
                                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1.e-13))[0, 0]
                     for p, k, a in zip(xy, K, d)])
    M = (T[:, :2] - rays[:, :, None]*T[:, 2:3]).reshape(-1, 4)
    X, _, rank, _ = np.linalg.lstsq(M[:, :3], -M[:, 3], rcond=None)
    if rank != 3 or not np.isfinite(X).all():
        return '视线退化', None, None
    if np.any((T[:, 2, :3] @ X + T[:, 2, 3]) == 0):
        return '初始解落在投影奇点', None, None

    def residual(q):
        return (project(q, T, K, d)[0] - xy).reshape(-1)

    result = least_squares(residual, X, method='lm', ftol=1.e-11, xtol=1.e-11, gtol=1.e-11)
    if not result.success or not np.isfinite(result.x).all() or np.linalg.matrix_rank(result.jac) < 3:
        return '三角化未收敛或不可观测', None, None
    uv, depth = project(result.x, T, K, d)
    if not np.all(depth > 0):
        return '非正深度', None, None
    return '已解', result.x, np.linalg.norm(uv - xy, axis=1)


def summarize(values):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return dict(n=0)
    return dict(n=int(finite.size), mean=float(finite.mean()), within_1=int((finite<=1.).sum()), median=float(np.median(finite)),
                p95=float(np.percentile(finite, 95)), maximum=float(np.max(finite)),
                rms=float(np.sqrt(np.mean(finite**2))))


def table(path, fields, rows):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for row in rows:
            if len(row) != len(fields):
                raise ValueError('结果表列数错误')
            writer.writerow(row)


def export(out, calib, frames, stamps, labels, obs, reason=None):
    n, c, m = len(frames), len(calib.cameras), len(labels)
    if not n or len(set(frames)) != n or not m or len(set(labels)) != m:
        raise ValueError('帧或标记清单缺失或重复')
    if stamps.shape != (n, c) or obs.shape != (n, c, m, 2):
        raise ValueError('时间戳、坐标与标记数不一致')
    ok = np.isfinite(obs).all(-1)
    if np.isinf(obs).any() or np.any(ok != np.isfinite(obs).any(-1)):
        raise ValueError('不允许半个像素坐标或无限值')
    if reason is not None and reason.shape != ok.shape:
        raise ValueError('逐点状态尺寸不一致')
    xyz = np.full((n, m, 3), np.nan)
    errors = np.full((n, c, m), np.nan)
    counts, details, points = {}, [], []
    for i, frame in enumerate(frames):
        for j, label in enumerate(labels):
            mask = ok[i, :, j]
            status, point, err = triangulate(obs[i, mask, j], calib.T[mask], calib.K[mask], calib.d[mask])
            counts[status] = counts.get(status, 0) + 1
            if point is not None:
                xyz[i, j] = point
                errors[i, mask, j] = err
            points.append([frame, label, int(mask.sum()), status, *(['']*3 if point is None else point),
                           '' if err is None else np.sqrt(np.mean(err**2)), '' if err is None else max(err)])
            for k, cam in enumerate(calib.cameras):
                why = reason[i, k, j] if reason is not None else ('已观测' if mask[k] else '未识别')
                details.append([frame, cam, stamps[i, k], label, int(mask[k]), why,
                                *(obs[i, k, j] if mask[k] else ['', '']), status,
                                errors[i, k, j] if np.isfinite(errors[i, k, j]) else ''])
    table(out/'逐点跟踪.csv', ['帧号','相机','采集时间戳','物理点','有坐标','原算法状态',
                             '原图x_top','原图y_top','三维状态','重投影偏差_px'], details)
    table(out/'逐点三维.csv', ['帧号','物理点','观测相机数','三维状态','X_m','Y_m','Z_m',
                             '重投影均方根_px','最大重投影偏差_px'], points)
    with (out/'measurements.npz').open('xb') as f:
        np.savez(f, frames=frames, cameras=calib.cameras, timestamps=stamps, identities=labels,
                 obs=obs, xyz=xyz, error_px=errors, T=calib.T, K=calib.K, distortion=calib.d)
    stats = dict(frames=n, observed=int(ok.sum()), slots=ok.size, missing=int((~ok).sum()),
                 per_identity={k:int(ok[:, :, j].sum()) for j, k in enumerate(labels)},
                 xyz_slots=n*m, xyz_solved=counts.get('已解', 0), xyz_status=counts,
                 reprojection_px=summarize(errors),
                 accuracy='重投影是几何自洽性，不能代替独立像素真值。单视角不填三维，不按误差剔点。')
    save(out/'measurements.json', stats)
    return stats
