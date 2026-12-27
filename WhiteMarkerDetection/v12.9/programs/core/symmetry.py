"""按本次已识别点提取未重采样的原始图像窗口。"""
import numpy as np
from kernels import library
from scipy.optimize._lsq.least_squares import construct_loss_function, TERMINATION_MESSAGES, make_strictly_feasible
from scipy.optimize._lsq.trf import trf

N_ANGLE, N_RADIAL = 48, 16
# 每个方向只用半周。半径平方等距的中点求积在椭圆内对应等面积权重。
angle = np.pi*(np.arange(N_ANGLE)+.5)/N_ANGLE
basis = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
radii = np.sqrt((2*np.arange(N_RADIAL)+1)/N_RADIAL)
QUAD = (basis[:, None, :]*radii[None, :, None]).reshape(-1, 2)


class OppositePixels:
    """同一个双线性多项式求反向像素对的残差及解析导数。"""
    def __init__(self, gray, offsets):
        self.gray = np.ascontiguousarray(gray, np.float64)
        self.offsets = np.ascontiguousarray(offsets, np.float64)
        if (self.gray.ndim != 2 or min(self.gray.shape) < 2 or max(self.gray.shape) > 20000
                or self.offsets.ndim != 2 or self.offsets.shape[1] != 2 or not 2 <= len(self.offsets) <= len(QUAD)):
            raise ValueError('对称像素对的尺寸或数量非法')
        self.n = len(self.offsets)
        self.derivative = np.empty_like(self.offsets)
        self.key = None
        self.paired = library().paired
        self.args = (self.gray.ctypes.data, *self.gray.shape, self.offsets.ctypes.data, self.n)
        self.derivative_ptr = self.derivative.ctypes.data

    def residual(self, z):
        y = np.empty(self.n)
        if self.paired(*self.args, z[0], z[1], y.ctypes.data, self.derivative_ptr) != self.n:
            raise IndexError('中心试探超出原始双线性像素支撑')
        self.key = z.copy()
        return y

    def jacobian(self, z):
        if not np.array_equal(z, self.key):
            self.residual(z)
        return self.derivative.copy()


def _solve(fun, x0, *, jac, bounds, loss, f_scale, xtol, ftol, max_nfev):
    # 固定版本的 least_squares 使用下列同一有界信赖域例程和默认参数。
    # 本问题只提供两列解析导数，不构造数值差分和稀疏求解入口。
    lo, hi = bounds
    if x0.shape != (2,) or np.any(lo >= hi) or np.any(x0 < lo) or np.any(x0 > hi):
        raise ValueError('二维对称中心的可行域无效')
    x = make_strictly_feasible(x0, lo, hi)
    f, J = fun(x), jac(x)
    if f.ndim != 1 or not np.isfinite(f).all() or J.shape != (len(f), 2):
        raise ValueError('解析导数和残差无效')
    rho = construct_loss_function(len(f), loss, f_scale)
    result = trf(fun, jac, x, f, J, lo, hi, ftol, xtol, 1e-8, max_nfev,
                 np.ones(2), rho, 'exact', {}, 0, callback=None)
    result.message = TERMINATION_MESSAGES[result.status]
    result.success = result.status > 0
    return result


def _noise(im):
    if (im.dtype != np.uint8 or im.strides[1] != 1 or min(im.shape) < 2 or max(im.shape) > 20000
            or not im.shape[1] <= abs(im.strides[0]) <= 20000):
        raise ValueError('估计噪声要求横向连续的八位灰度窗口')
    value = library().haar_mad(im.ctypes.data, *im.shape, im.strides[0])
    if value < 0:
        raise ArithmeticError('噪声窗口未完成')
    return max(value / .6744897502, 1/np.sqrt(12.))


def fit(gray, center, diameters, angle_deg):
    """椭圆投影在中心对称散焦或匀速直线拖影下仍关于中心反演对称。"""
    im = np.asarray(gray)
    p = np.asarray(center, dtype=np.float64)
    d = np.asarray(diameters, dtype=np.float64)
    if im.ndim != 2 or p.shape != (2,) or d.shape != (2,):
        raise ValueError('需要单通道图像、二维初始中心和两个轴长')
    if not np.isfinite([*p, *d, angle_deg]).all() or np.any(d <= 0):
        raise ValueError('无效初始椭圆')
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    axes = .5*d[:, None]*np.array([[c, s], [-s, c]])
    # 用两倍椭圆面积同时覆盖亮区和边缘。搜索域以初始椭圆的外接矩形为界。
    # 若邻近画幅边界，中心与偏移量各占剩余余量的一半，所有迭代使用相同像素对。
    limits = np.minimum(p, np.array(im.shape[::-1])-1.-p)
    room = np.minimum(limits/2, np.linalg.norm(axes, axis=0))
    shift = (QUAD*(.5*d))@np.array([[c, s], [-s, c]])
    offsets = shift[(abs(shift) < limits-room).all(axis=1)]
    if len(offsets) < 2 or np.any(room <= 0):
        raise ArithmeticError('对称像元覆盖不足')
    # 单位范数 Haar 对角差的噪声方差与独立像元相同。量化步长为一个灰阶。
    noise = _noise(im)
    # 对称差包含两次测量噪声。平滑绝对值损失降低局部反光的影响，不对观测点做筛选。
    objective = OppositePixels(im, offsets)
    result = _solve(objective.residual, p, jac=objective.jacobian,
                           bounds=(p-room, p+room), loss='soft_l1', f_scale=np.sqrt(2.)*noise,
                           xtol=1e-7, ftol=1e-7, max_nfev=80)
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError(f'中心求解失败 {result.message}')
    if result.active_mask.any() or np.linalg.matrix_rank(result.jac) != 2:
        raise ArithmeticError('拟合触界或中心不可辨识')
    return result.x, (len(offsets), noise, result.nfev, result.cost/len(offsets),
                      np.linalg.norm(result.fun)/np.sqrt(len(result.fun)))
