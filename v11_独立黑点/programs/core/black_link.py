"""仅从检测到的暗峰中心估计视图间对应。投影变换只产生身份假设，不修正实测像素。"""
import cv2
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from constellation import one_to_one
from calib_scene import points
from spot_pairs import stereo


def neighbor_scale(x):
    if len(x) < 2:
        raise ValueError('单点集合没有间距')
    return float(np.median(cKDTree(x).query(x, k=2)[0][:, 1]))


def dot_descriptor(xy, scale, n=17):
    """暗斑邻域的高斯核密度。坐标用图上典型点间距归一化，不读取背景像素。"""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('点集尺度未定义')
    grid = np.linspace(-2, 2, n)
    tree = cKDTree(xy)
    center, neighbor = tree.sparse_distance_matrix(tree, 2.4*scale, output_type='coo_matrix').nonzero()
    diff = (xy[neighbor]-xy[center])/scale
    gx, gy = np.exp(-.5*((diff[:, :, None]-grid)/.20)**2).transpose(1, 0, 2)
    out = np.zeros((len(xy), n*n), np.float32)
    np.add.at(out, center, (gx[:, :, None]*gy[:, None]).reshape(-1, n*n))
    size = np.linalg.norm(out, axis=1, keepdims=True)
    np.divide(out, size, out=out, where=size > 0)
    return out


def affine_seed(a, b, radius):
    """双向最近邻只用于生成假设。最终同帧点集指派另求解。"""
    scale = np.sqrt(neighbor_scale(a)*neighbor_scale(b))
    score = dot_descriptor(a, scale) @ dot_descriptor(b, scale).T
    j = np.argmax(score, axis=1)
    i = np.arange(len(a))
    good = (np.argmax(score, axis=0)[j] == i) & (score[i, j] > 0)
    if good.sum() < 3:
        return None
    matrix, mask = cv2.estimateAffine2D(a[good], b[j[good]], ransacReprojThreshold=radius,
                        maxIters=4000, confidence=.999, refineIters=12)
    if matrix is None or int(mask.sum()) < 4:
        return None
    return np.vstack((matrix, [0., 0., 1.]))


def view(xy, P):
    """去除镜头畸变后用几何平均焦距表示角度，保持像素量级。"""
    return points(xy, P)*np.sqrt(P[0]*P[1])


def transfer(x, H):
    rays = x @ H[:, :2].T + H[:, 2]
    if not np.isfinite(rays).all() or (rays[:, 2] == 0).any():
        raise ValueError('变换中出现无穷远点')
    return rays[:, :2]/rays[:, 2:]


def symmetric(a, b, H, radius):
    """双向像点传递误差。折叠到同一像点的变换不能重复使用该测量。"""
    if H is None or np.linalg.matrix_rank(H) < 3:
        return np.empty(0, int), np.empty(0, int), np.empty(0)
    f = transfer(a, H)
    g = transfer(b, np.linalg.inv(H))
    cost = .5*(cdist(f, b, 'sqeuclidean')+cdist(a, g, 'sqeuclidean'))
    ids, residual = one_to_one(cost, radius**2)
    ok = np.flatnonzero(ids >= 0)
    return ok, ids[ok], np.sqrt(residual[ok])


def cross_seed(a, b, left, right, T, P, tolerance, radius):
    """依据极线关系生成同期黑点匹配，寻找支持局部射影模型的初始对应。"""
    uv = np.vstack((a, b))
    cam = np.repeat([left, right], [len(a), len(b)])
    edges, _, _ = stereo(uv, cam, T, P, tolerance)
    if len(edges) < 5:
        return None
    if left > right:
        edges = edges[:, ::-1]
    x = view(a, P[left])
    y = view(b, P[right])
    s, t = edges.T
    H, inliers = cv2.findHomography(x[s], y[t-len(a)], cv2.USAC_MAGSAC, radius,
                                   maxIters=30000, confidence=.999)
    return H
