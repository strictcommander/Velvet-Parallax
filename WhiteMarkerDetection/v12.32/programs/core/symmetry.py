"""固定原图采样对、双线性解析梯度和中心对称损失，求解二维有界中心。"""
import numpy as np
from kernels import library
from scipy.optimize._lsq.common import find_active_constraints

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
        self.paired = library().paired
        self.args = (self.gray.ctypes.data, *self.gray.shape, self.offsets.ctypes.data, self.n)
        self.derivative_ptr = self.derivative.ctypes.data

    def residual(self, z):
        y = np.empty(self.n)
        if self.paired(*self.args, z[0], z[1], y.ctypes.data, self.derivative_ptr) != self.n:
            raise IndexError('中心试探超出原始双线性像素支撑')
        return y


def _noise(im):
    if (im.dtype != np.uint8 or im.strides[1] != 1 or min(im.shape) < 2 or max(im.shape) > 20000
            or not im.shape[1] <= abs(im.strides[0]) <= 20000):
        raise ValueError('估计噪声要求横向连续的八位灰度窗口')
    value = library().haar_mad(im.ctypes.data, *im.shape, im.strides[0])
    if value < 0:
        raise ArithmeticError('噪声窗口未完成')
    return max(value / .6744897502, 1/np.sqrt(12.))


def pixel_rhs(shape,x,offsets,J,w):
    h,width=shape
    n=len(offsets)
    if (not 2<=h<=20000 or not 2<=width<=20000 or not 2<=n<=len(QUAD)
            or x.shape!=(2,) or J.shape!=(n,2) or offsets.shape!=(n,2) or w.shape!=(n,)
            or any(v.dtype!=np.float64 or not v.flags.c_contiguous for v in (x,offsets,J,w))):
        raise ValueError('原像素贡献计算要求连续双精度采样和对应权重')
    B=np.zeros((2,h*width))
    m=library().pixel_rhs(h,width,n,x.ctypes.data,offsets.ctypes.data,J.ctypes.data,w.ctypes.data,B.ctypes.data)
    if m==-2:
        raise IndexError('双线性像素超出原灰度窗口')
    if not 0<m<=h*width:
        raise ArithmeticError('原像素贡献未完整计算')
    return B[:,:m]


def sensor_precision(shape,x,offsets,J,w,H,noise):
    """固定中心、像素对、稳健权和雅可比，在同一原始像素上合并双线性采样的贡献。"""
    B=pixel_rhs(shape,x,offsets,J,w)
    # 未被使用的像素对应零列，其导数严格为零。只解有贡献的列。
    # 恢复原列序后再做内积，保留相同的浮点求和顺序。
    used=(B[0]!=0.)|(B[1]!=0.)
    G=np.zeros_like(B)
    G[:,used]=np.linalg.solve(H,B[:,used])
    C=noise**2*(G@G.T)
    if not np.isfinite(C).all() or np.linalg.eigvalsh(C)[0]<=0.:
        raise ValueError('原像素噪声传播的协方差不正定')
    M=np.linalg.inv(C)
    return (M+M.T)*.5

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
    x=p.copy();lo=p-room;hi=p+room
    xtol=ftol=1.e-7;scale=np.sqrt(2.)*noise
    count=library().fit_center(*objective.args,x.ctypes.data,lo.ctypes.data,hi.ctypes.data,scale,xtol,ftol,80)
    if count==-2:raise IndexError('中心试探超出原始双线性像素支撑')
    if count==0:raise ArithmeticError('中心求解失败 The maximum number of function evaluations is exceeded.')
    if count<0 or not np.isfinite(x).all():raise RuntimeError(f'二维信赖域求解异常 {count}')
    y=objective.residual(x)
    J=objective.derivative
    q=1.+(y/scale)**2
    w=q**(-.75)
    if find_active_constraints(x,lo,hi,rtol=xtol).any() or np.linalg.matrix_rank(J*w[:,None])!=2:
        raise ArithmeticError('拟合触界或中心不可辨识')
    # 本次中心处，线性化像素对的残差。损失对灰度差的二阶导数为 w²。
    D=J*w[:,None]
    H=D.T@D
    if not np.isfinite(H).all() or np.linalg.eigvalsh(H)[0]<=0.:
        raise ValueError('光度中心信息矩阵不正定')
    return x,(len(offsets),noise,count,scale**2*(np.sqrt(q)-1.).mean(),np.linalg.norm(y)/np.sqrt(len(y))),H,sensor_precision(im.shape,x,offsets,J,w,H,noise)
