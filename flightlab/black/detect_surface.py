"""v11 从暗斑的二维半高椭圆估计刚体表面面积矩。使用有畸变的相机局部投影，不生成像点。"""
import numpy as np
from scipy.optimize import least_squares

from calib_optics import camera_frame, distortion
from detect_spots import FWHM

# 以对称矩阵的正交基堆叠观测，非对角项的平方贡献两次。
SQ2 = np.sqrt(2.)
BASIS = np.zeros((6, 3, 3))
BASIS[np.arange(3), np.arange(3), np.arange(3)] = 1.
BASIS[[3, 4, 5], [0, 0, 1], [1, 2, 2]] = 1./SQ2
BASIS[[3, 4, 5], [1, 2, 2], [0, 0, 1]] = 1./SQ2
_FACTOR = np.zeros((5, 3, 2))
_FACTOR[np.arange(5), [0, 1, 1, 2, 2], [0, 0, 1, 0, 1]] = 1.


def ellipse_rows(pool, frames, ids, obs=None):
    """按原始观测号读取同一 Pool 的椭圆，缺失整项均为 NaN。"""
    ids, frames = np.asarray(ids), np.asarray(frames)
    if (ids.ndim != 3 or ids.dtype.kind != 'i' or (ids < -1).any()
            or frames.shape != ids.shape[:1] or not np.isin(frames, pool.frames).all()):
        raise ValueError('身份维度、帧或编号不符')
    known = ids >= 0
    rows = pool.locate(ids[known])
    f, c, _ = np.where(known)
    if (not np.array_equal(pool.frame[rows], frames[f]) or not np.array_equal(pool.cam[rows], c)
            or len(np.unique(rows)) != len(rows)):
        raise ValueError('暗斑被重复使用或帧、相机错误')
    if obs is not None:
        obs = np.asarray(obs)
        if (obs.shape != ids.shape+(2,) or not np.isnan(obs[~known]).all()
                or not np.array_equal(pool.xy[rows], obs[known])):
            raise ValueError('输入中心与原始暗斑不一致')
    result = np.full((3,)+ids.shape, np.nan)
    result[:, known] = np.stack([pool.minor[rows], pool.major[rows], pool.angle[rows]])
    return tuple(result)


def _validate(T, P, pose, body):
    camera_frame(T, P)
    if pose.ndim != 3 or pose.shape[1:] != (3, 4) or body.ndim != 2 or body.shape[1] != 3:
        raise ValueError('要求逐帧位姿和三维机体点')
    flat = pose.reshape(len(pose), 12)
    ok = np.isfinite(flat).all(1)
    if not (ok | np.isnan(flat).all(1)).all() or not np.isfinite(body).all():
        raise ValueError('位姿只能整帧缺失，机体点须全部为有限量')
    rotation = pose[ok, :, :3]
    if (np.any(np.abs(np.linalg.det(rotation)-1.) > 1.e-7)
            or np.any(np.abs(rotation@rotation.transpose(0, 2, 1)-np.eye(3)) > 1.e-7)):
        raise ValueError('机体旋转矩阵不合规')


def _local(T, P, pose, body, f, c, b):
    """相机像素对机体坐标的局部雅可比，以及机体系中由点指向光心的单位向量。"""
    world = np.einsum('nij,nj->ni', pose[f, :, :3], body[b])+pose[f, :, 3]
    xyz = np.einsum('nij,nj->ni', T[c, :, :3], world)+T[c, :, 3]
    z = xyz[:, 2]
    active = z > 0
    jac = np.full((len(z), 2, 3), np.nan)
    direction = np.full((len(z), 3), np.nan)
    if active.any():
        cam = c[active]
        ray = xyz[active]
        transform = T[cam, :, :3]@pose[f[active], :, :3]
        jac[active] = distortion(ray, P[cam], True)[1]@transform
        unit = ray/np.linalg.norm(ray, axis=1)[:, None]
        direction[active] = -np.einsum('nji,nj->ni', transform, unit)
    return jac, direction, z


def _pack(matrix):
    return np.stack((matrix[..., 0, 0], matrix[..., 1, 1], SQ2*matrix[..., 0, 1]), axis=-1)


def ellipse_moment(minor, major, angle):
    """由高斯等效半高全宽和短轴角得到像素二阶矩，角度以度表示。"""
    theta = np.deg2rad(angle)
    u, v = np.cos(theta), np.sin(theta)
    a, b = minor/FWHM, major/FWHM
    half = np.stack((a*u, -b*v, a*v, b*u), axis=-1).reshape(theta.shape+(2, 2))
    return half@half.swapaxes(-1, -2)


def _fit(j, y):
    # 先将所有机位的等权像素矩误差正交压缩为六个系数，再求秩二半正定解。
    # 自由形状具有五个参数。对称面积矩的零特征向量即局部法线，无向。
    design = _pack((j[:, None]@BASIS)@j[:, None].swapaxes(-1, -2)).transpose(0, 2, 1).reshape(-1, 6)
    target = _pack(y).ravel()
    coeff, _, rank, singular = np.linalg.lstsq(design, target, rcond=None)
    if rank < 6:
        return None, 'insufficient_views', np.inf
    condition = singular[0]/singular[-1]
    q, r = np.linalg.qr(design, mode='reduced')
    rhs = q.T@target
    _, directions = np.linalg.eigh(np.einsum('i,ijk->jk', coeff, BASIS))
    # 固定面内基的旋转自由度，用一个三乘二的下梯形因子表示平面内的任意椭圆。
    scale = np.trace(y, axis1=1, axis2=2).sum()/np.sum(j*j)
    if not scale > 0:
        return None, 'no_area', condition
    factors = np.sqrt(scale)*(directions[:, ::-1]@_FACTOR)

    def factor(x):
        return np.einsum('i,ijk->jk', x, factors)

    def residual(x):
        h = factor(x)
        return r@np.einsum('ijk,jk->i', BASIS, h@h.T)-rhs

    def derivative(x):
        h = factor(x)
        return 2*r@np.einsum('ijk,ljk->il', BASIS, factors@h.T)

    opt = least_squares(residual, [1., 0., 1., 0., 0.], jac=derivative, method='lm',
                        xtol=1.e-11, ftol=1.e-11, gtol=1.e-11, max_nfev=200)
    if not opt.success:
        return None, 'not_converged', condition
    if np.linalg.matrix_rank(opt.jac) < 5:
        return None, 'degenerate_surface', condition
    h = factor(opt.x)
    return h@h.T, 'ok', condition


def fit_surface(T, P, pose, body, minor, major, angle, *, blur_variance=1./12):
    """按暗斑身份求机体坐标二阶矩。三列椭圆均为帧、相机、身份的数组，整项 NaN 为未观测。

    默认扣除方形像元积分的单轴方差 1/12 px²。额外模糊未知时保留在等效斑点矩中。
    支持每机指定总模糊方差。输出 normal 为单位轴，只有 oriented 为真时才定向。
    """
    T, P, pose, body, minor, major, angle = (
        np.asarray(a, dtype=float) for a in (T, P, pose, body, minor, major, angle))
    _validate(T, P, pose, body)
    size = len(pose), len(T), len(body)
    if not all(v.shape == size for v in (minor, major, angle)):
        raise ValueError('椭圆维度与帧、相机和身份数不一致')
    seen = np.isfinite(minor) & np.isfinite(major) & np.isfinite(angle)
    missing = np.isnan(minor) & np.isnan(major) & np.isnan(angle)
    if not (seen | missing).all() or (minor[seen] <= 0).any() or (major[seen] < minor[seen]).any():
        raise ValueError('椭圆参数无效或部分缺失')
    variance = np.broadcast_to(np.asarray(blur_variance, dtype=float), (len(T),)).copy()
    if not np.isfinite(variance).all() or (variance < 0).any():
        raise ValueError('模糊方差必须非负且有限')
    f, c, b = np.where(seen)
    jac, direction, depth = _local(T, P, pose, body, f, c, b)
    if not (depth > 0).all():
        raise ValueError('有实测椭圆的时刻必须具有有效位姿和正深度')
    target = ellipse_moment(minor[seen], major[seen], angle[seen])-variance[c, None, None]*np.eye(2)
    moment = np.full((len(body), 3, 3), np.nan)
    normal = np.full((len(body), 3), np.nan)
    area = np.full(len(body), np.nan)
    oriented = np.zeros(len(body), bool)
    status = np.full(len(body), 'unmeasured', dtype='<U24')
    condition = np.full(len(body), np.nan)
    incidence = np.full(size, np.nan)
    error = np.full(size, np.nan)
    ordering = np.argsort(b, kind='stable')
    support = np.bincount(b, minlength=len(body))
    offsets = np.r_[0, np.cumsum(support)]
    for k in np.flatnonzero(support):
        rows = ordering[offsets[k]:offsets[k+1]]
        cov, status[k], condition[k] = _fit(jac[rows], target[rows])
        if cov is None:
            continue
        moment[k] = cov
        eig, vectors = np.linalg.eigh(cov)
        if not eig[1] > 0:
            raise ArithmeticError('秩二暗斑的面内二阶矩必须正定')
        area[k] = np.pi*FWHM**2*.25*np.sqrt(eig[1]*eig[2])
        axis = vectors[:, 0]
        cosine = direction[rows]@axis
        # 只在所有观测方向处于同一开半球时，依靠单面可见假设定向。否则保留正负二义。
        oriented[k] = (cosine > 0).all() or (cosine < 0).all()
        if (cosine < 0).all() or (not oriented[k] and axis[np.argmax(np.abs(axis))] < 0):
            axis = -axis
            cosine = -cosine
        normal[k] = axis
        incidence[f[rows], c[rows], k] = cosine
        j = jac[rows]
        residual = j@cov@j.transpose(0, 2, 1)-target[rows]
        error[f[rows], c[rows], k] = np.linalg.norm(residual, axis=(1, 2))
    return dict(moment=moment, normal=normal, oriented=oriented, area=area, status=status,
                condition=condition, support=support, blur_variance=variance,
                measured_cosine=incidence, error_px2=error)


def surface_visibility(T, P, pose, body, model):
    """投影局部暗斑。面积为半高椭圆面积，面积不含模糊，直径含模糊。不推断遮挡。

    facing 为带方向判断的三态值，1 为正面、0 为背面或零投影、-1 为未知。
    axis_cosine 在法向未定时只可取绝对值或同时考虑正负两支。画幅和实际暗斑存在性须另检验。
    """
    T, P, pose, body = (np.asarray(a, dtype=float) for a in (T, P, pose, body))
    _validate(T, P, pose, body)
    normal, moment = model['normal'], model['moment']
    variance, oriented = model['blur_variance'], model['oriented']
    if (normal.shape != body.shape or moment.shape != (len(body), 3, 3)
            or oriented.shape != (len(body),) or variance.shape != (len(T),)):
        raise ValueError('面积矩模型与机体身份或相机不一致')
    size = len(pose), len(T), len(body)
    result = {k: np.full(size, np.nan) for k in ('axis_cosine', 'area_px2', 'minor', 'major', 'angle', 'depth')}
    facing = np.full(size, -1, dtype=np.int8)
    # 全时段预测分块以控制峰值内存。
    for first in range(0, len(pose), 32):
        f, c, b = np.indices((min(32, len(pose)-first), len(T), len(body))).reshape(3, -1)
        f += first
        j, direction, depth = _local(T, P, pose, body, f, c, b)
        result['depth'][f, c, b] = depth
        facing[f[depth <= 0], c[depth <= 0], b[depth <= 0]] = 0
        use = (depth > 0) & np.isfinite(normal[b]).all(1)
        f, c, b, j = f[use], c[use], b[use], j[use]
        if not len(b):
            continue
        cosine = np.einsum('ni,ni->n', direction[use], normal[b])
        proj = j@moment[b]@j.transpose(0, 2, 1)
        eig, axes = np.linalg.eigh(proj+variance[c, None, None]*np.eye(2))
        if np.any(eig[:, 0] < 0):
            raise ArithmeticError('预测的像素二阶矩不是半正定矩阵')
        axis = axes[:, :, 0]
        result['axis_cosine'][f, c, b] = cosine
        # 局部投影的面积因子为雅可比两行叉积在表面法线上的分量。
        factor = np.einsum('ni,ni->n', np.cross(j[:, 0], j[:, 1]), normal[b])
        result['area_px2'][f, c, b] = np.abs(factor)*model['area'][b]
        result['minor'][f, c, b] = FWHM*np.sqrt(eig[:, 0])
        result['major'][f, c, b] = FWHM*np.sqrt(eig[:, 1])
        result['angle'][f, c, b] = np.rad2deg(np.arctan2(axis[:, 1], axis[:, 0])) % 180.
        facing[f, c, b] = np.where(oriented[b], (cosine > 0).astype(np.int8), -1)
    result['facing'] = facing
    return result
