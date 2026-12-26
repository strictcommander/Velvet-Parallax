"""计算有限点集的仿射维数，供相机、位姿和独立三角测量检查共用。"""
import numpy as np


def point_rank(points):
    """以实测点为基点。n 个点最多给出 n−1 个独立方向。"""
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] not in (2, 3) or not np.isfinite(x).all():
        raise ValueError('要求有限的二维或三维坐标矩阵')
    if len(x) < 2:
        return 0
    # 去均值会让仅两个点产生两行带独立舍入误差的向量。直接差分只产生一行。
    return int(np.linalg.matrix_rank(x[1:] - x[0]))
