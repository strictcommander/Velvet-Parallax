"""按本次已识别点提取未重采样的原始图像窗口。"""
from tracks import files
import numpy as np
import struct
from scipy.optimize import least_squares
N_ANGLE, N_RADIAL = 48, 16
# 每个方向只用半周。半径平方等距的中点求积在椭圆内对应等面积权重。
angle = np.pi*(np.arange(N_ANGLE)+.5)/N_ANGLE
basis = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
radii = np.sqrt((2*np.arange(N_RADIAL)+1)/N_RADIAL)
QUAD = (basis[:, None, :]*radii[None, :, None]).reshape(-1, 2)


class OppositePixels:
    """计算配对像素的亮度差及其对中心位置的解析导数。"""

    def __init__(self, gray, offsets):
        self.gray = gray
        self.offsets = np.stack((offsets, -offsets), axis=0)
        self.key = None
        self.derivative = None

    def residual(self, z):
        x, y = (self.offsets+z).transpose(2, 0, 1)
        i, j = x.astype(np.int32), y.astype(np.int32)
        dx, dy = x-i, y-j
        a, b = self.gray[j, i], self.gray[j, i+1]
        c, d = self.gray[j+1, i], self.gray[j+1, i+1]
        # 用同一双线性插值多项式求亮度和导数。
        cross = d+a-b-c
        gx, gy = b-a+cross*dy, c-a+cross*dx
        level = a+(c-a)*dy+gx*dx
        self.derivative = np.column_stack((gx[0]-gx[1], gy[0]-gy[1]))
        self.key = z.copy()
        return level[0]-level[1]

    def jacobian(self, z):
        if not np.array_equal(z, self.key):
            self.residual(z)
        return self.derivative.copy()


def fit(gray, center, diameters, angle_deg):
    """椭圆投影在中心对称散焦或匀速直线拖影下仍关于中心反演对称。"""
    im = np.asarray(gray, dtype=np.float64)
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
    even = im[:im.shape[0]//2*2, :im.shape[1]//2*2]
    hh = (even[::2, ::2]-even[1::2, ::2]-even[::2, 1::2]+even[1::2, 1::2])/2.
    noise = max(np.median(abs(hh-np.median(hh)))/.6744897502, 1/np.sqrt(12.))
    # 对称差包含两次测量噪声。平滑绝对值损失降低局部反光的影响，不对观测点做筛选。
    objective = OppositePixels(im, offsets)
    result = least_squares(objective.residual, p, jac=objective.jacobian,
                           bounds=(p-room, p+room), loss='soft_l1', f_scale=np.sqrt(2.)*noise,
                           xtol=1e-7, ftol=1e-7, max_nfev=80)
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError(f'中心求解失败 {result.message}')
    if result.active_mask.any() or np.linalg.matrix_rank(result.jac) != 2:
        raise ArithmeticError('拟合触界或中心不可辨识')
    return result.x, (len(offsets), noise, result.nfev, result.cost/len(offsets),
                      np.linalg.norm(result.fun)/np.sqrt(len(result.fun)))
def window(cam, frame, x, y):
    """读取绝对 64 像素网格及周围八格，不翻写或重采样原图。"""
    w, h, cell = 4096, 3000, 64
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError('原图坐标越界')
    x0, y0 = int(x//cell)*cell, int(y//cell)*cell
    left, top = max(x0-cell, 0), max(y0-cell, 0)
    right, bottom = min(x0+2*cell, w), min(y0+2*cell, h)
    with files(cam, frame).open('rb') as fp:
        head = fp.read(1078)
        spec = struct.unpack_from('<2sI4xIIiiHHI', head)
        if spec != (b'BM', w*h+1078, 1078, 40, w, h, 1, 8, 0):
            raise ValueError('不是原始 8 位灰度 BMP')
        palette = np.frombuffer(head, dtype=np.uint8, offset=54).reshape(256, 4)
        if not np.array_equal(palette[:, :3], np.repeat(np.arange(256)[:, None], 3, axis=1)):
            raise ValueError('非线性调色板')
        fp.seek(1078+(h-bottom)*w)
        raw = np.frombuffer(fp.read((bottom-top)*w), dtype=np.uint8).reshape(bottom-top, w)
    return raw[::-1, left:right].copy(), np.array([left, top], dtype=float)
