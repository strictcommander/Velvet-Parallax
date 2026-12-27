"""原始测量单位、相机参数和逐次新建的运行记录。"""
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import json
import numpy as np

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
        if not np.array_equal(self.K[:, 0, 0], self.K[:, 1, 1]):
            raise ValueError('要求每台相机的像素横纵焦距相同')
        if self.d.shape != (len(self.cameras), 5) or np.any(self.d[:, 4] != 0):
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
