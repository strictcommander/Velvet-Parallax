"""全幅暗斑尺度空间与原始灰度定位。只读取输入 BMP，不使用其他观测。"""
import struct
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import least_squares
from black_data import CAMERAS as CAMS

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
ROOT = Path(__file__).resolve().parents[2]
HEIGHT, WIDTH = 3000, 4096
OCTAVES = 5
ALPHA = .01
FWHM = np.sqrt(8*np.log(2.))
COLUMNS = ('seed_x', 'seed_y', 'scale', 'response', 'moment_x', 'moment_y',
           'x', 'y', 'minor', 'major', 'angle', 'gray', 'contrast', 'quality',
           'rms', 'sigma_x', 'sigma_y', 'cov_xy', 'status', 'nfev')
STATUS = {0: '正常', 1: '画幅内像元不足', 2: '局部明暗无有效反差',
          3: '非线性优化未收敛', 4: '局部模型不可辨识', 5: '拟合非暗斑',
          6: '半高椭圆超出观测域'}


def read_gray(frame, cam, input_root=ROOT/'input'):
    path = Path(input_root)/CAMS[cam]/f'frame_{frame:06d}.bmp'
    data = np.fromfile(path, dtype=np.uint8)
    spec = struct.unpack_from('<2sI4xIIiiHHI', data)
    if spec != (b'BM', WIDTH*HEIGHT+1078, 1078, 40, WIDTH, HEIGHT, 1, 8, 0):
        raise ValueError(f'灰度图规格错误 {path.name}')
    if len(data) != spec[1] or not np.all(data[54:1078].reshape(256, 4)[:, :3] == np.arange(256)[:, None]):
        raise ValueError(f'文件长度或调色板不符 {path.name}')
    return data[1078:].reshape(HEIGHT, WIDTH)[::-1]


def noise_level(image):
    # 从整幅栅格均匀抽取 2×2 对角 Haar 细节。单位范数差分保持独立高斯噪声的方差。
    a = image[:-1:8, :-1:8].astype(float)-image[:-1:8, 1::8]
    b = image[1::8, :-1:8].astype(float)-image[1::8, 1::8]
    h = .5*(a-b)
    return max(float(np.median(abs(h-np.median(h)))/.6744897502), 1/np.sqrt(12.))


def smooth(im, variance):
    sigma = float(np.sqrt(variance))
    radius = int(np.ceil(3*sigma))
    return cv2.GaussianBlur(im, (2*radius+1, 2*radius+1), sigma)


def maxima(current, previous, following, pitch, scale, threshold, dense_prev=None):
    # 在离散的 x、y 和尺度三个维度比较。保留所有显著暗极大值，不使用位置、帧号或邻帧信息。
    local = cv2.dilate(current, None)
    mask = (current >= local) & (current > threshold)
    mask &= current > cv2.dilate(previous, None)
    mask &= current >= cv2.dilate(following, None)
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    y, x = np.where(mask)
    return refine_maxima(current, y, x, pitch, scale, dense_prev)


def refine_maxima(current, y, x, pitch, scale, dense_prev=None):
    if dense_prev is not None:
        keep = current[y, x] > dense_prev[y, x]
        y, x = y[keep], x[keep]
    if not len(y):
        return np.empty((0, 4))
    # 二次尺度空间插值提供连续种子。矩阵非负定时不能证实孤立暗峰。
    v = current[y, x].astype(float)
    xx = 2*v-current[y, x-1]-current[y, x+1]
    yy = 2*v-current[y-1, x]-current[y+1, x]
    xy = (current[y-1, x+1]+current[y+1, x-1]-current[y+1, x+1]-current[y-1, x-1])*.25
    det = xx*yy-xy*xy
    valid = (xx > 0) & (det > 0)
    dx = .5*(current[y, x+1]-current[y, x-1])
    dy = .5*(current[y+1, x]-current[y-1, x])
    ux = (yy*dx-xy*dy)[valid]/det[valid]
    uy = (xx*dy-xy*dx)[valid]/det[valid]
    use = (abs(ux) <= 1) & (abs(uy) <= 1)
    return np.column_stack(((x[valid]+ux)*pitch, (y[valid]+uy)*pitch,
                            np.full(len(ux), scale), v[valid]))[use]


def seeds(gray, noise, dense=True):
    # 外层减内层的高斯差。外、内标准差之比固定为 2，相邻层几何均值相差根号 2。
    # 采用最细层离散卷积核的二范数作为各层噪声尺度上界，再用全图比较数标定阈值。
    inner = cv2.getGaussianKernel(7, np.sqrt(.5))
    outer = cv2.getGaussianKernel(11, np.sqrt(2.))
    norm = np.linalg.norm(outer@outer.T-np.pad(inner@inner.T, 2))
    threshold = float(norm*noise*np.sqrt(2*np.log(2*OCTAVES*gray.size/ALPHA)))
    raw = np.ascontiguousarray(gray, dtype=np.float32)
    low = smooth(raw, .5)
    mid = smooth(raw, 1.)
    prev = mid-smooth(raw, .25)
    del raw
    high = smooth(low, 1.5)
    peaks = []
    dense_prev = None
    for octave in range(OCTAVES):
        pitch = 2**octave
        next_mid = smooth(mid, 3.)
        next_high = smooth(high, 6.)
        d0, d1, d2 = high-low, next_mid-mid, next_high-high
        peaks.append(maxima(d0, prev, d1, pitch, pitch, threshold, dense_prev))
        peaks.append(maxima(d1, d0, d2, pitch, np.sqrt(2.)*pitch, threshold))
        # 已低通滤波的偶数像元保持原始坐标，避免缩放半像素的系统偏移。
        # 下一层网格步距翻倍，同一比较半径在当前层覆盖完整 5×5 邻域。
        # 先在密层取极大值再抽样，保留奇数行、列的更强暗峰。
        if dense and octave+1 < OCTAVES:
            dense_prev = cv2.dilate(d1, np.ones((5, 5), np.uint8))[::2, ::2].copy()
        prev = d1[::2, ::2].copy()
        low, mid, high = (a[::2, ::2].copy() for a in (high, next_mid, next_high))
        del d0, d1, d2, next_mid, next_high
    s = np.vstack(peaks)
    return s[np.lexsort((s[:, 0], s[:, 1]))], threshold


class LocalDark:
    """原图上联合拟合线性照明、椭圆高斯暗斑和连续中心。"""

    def __init__(self, x, y, samples, noise):
        self.x, self.y, self.samples, self.noise = x, y, samples, noise
        self.key = None

    def residual(self, theta):
        b, bx, by, a, u, v, l, h, k = theta
        dx, dy = self.x-u, self.y-v
        s, t = l*dx+h*dy, k*dy
        g = np.exp(-.5*(s*s+t*t))
        dark = a*g
        self.error = (b+bx*self.x+by*self.y-dark)-self.samples
        self.key = theta.copy()
        self.fields = (dx, dy, s, t, g, dark)
        # 平滑绝对值损失的等价残差，尺度来自当前图像的独立灰度噪声。
        self.q = np.hypot(1., self.error/self.noise)
        self.p = np.sqrt(2./(self.q+1.))
        return self.error*self.p

    def jac(self, theta):
        if not np.array_equal(self.key, theta):
            self.residual(theta)
        l, h, k = theta[6:]
        dx, dy, s, t, g, dark = self.fields
        ds, dt = dark*s, dark*t
        derivative = np.column_stack((np.ones_like(g), self.x, self.y, -g, -ds*l,
                                      -ds*h-dt*k, ds*dx, ds*dy, dt*dy))
        return derivative/(self.q*self.p)[:, None]


def localize(gray, seed, noise):
    x0, y0, sig, response = seed
    result = np.full(len(COLUMNS), np.nan)
    result[:4] = seed
    result[-2:] = [1, 0]
    radius = int(np.ceil(3*sig))
    x, y = int(round(x0)), int(round(y0))
    left, top = max(0, x-radius), max(0, y-radius)
    tile = gray[top:y+radius+1, left:x+radius+1]
    if min(tile.shape) < 4:
        return result
    yy, xx = np.indices(tile.shape, dtype=float)
    u = (xx.ravel()+left-x0)/sig
    v = (yy.ravel()+top-y0)/sig
    z = tile.ravel().astype(float)
    r2 = u*u+v*v
    ring = r2 >= 2.5**2
    if ring.sum() < 3:
        return result
    mat = np.column_stack((np.ones(len(u)), u, v))
    coeff, _, rank, _ = np.linalg.lstsq(mat[ring], z[ring], rcond=None)
    if rank != 3:
        return result
    deficit = np.maximum(mat@coeff-z, 0.)*np.exp(-.5*r2)
    total = deficit.sum()
    if total <= 0:
        result[-2] = 2
        return result
    # 灰度矩法独立报告，不与非线性定位拼接。
    moment = np.array([u@deficit, v@deficit])/total
    result[4:6] = [x0, y0]+sig*moment
    # 高斯斑的峰值高斯差为其振幅的三分之一。
    objective = LocalDark(u, v, z, noise)
    initial = np.r_[coeff, 3*response, moment, 1., 0., 1.]
    fit = least_squares(objective.residual, initial, jac=objective.jac, method='lm',
                        x_scale='jac', max_nfev=50, ftol=1e-7, xtol=1e-7)
    result[-1] = fit.nfev
    if not fit.success or not np.isfinite(fit.x).all():
        result[-2] = 3
        return result
    b, bx, by, a, cx, cy, l, h, k = fit.x
    if a <= 0:
        result[-2] = 5
        return result
    s = np.array([[l, h], [0., k]])
    eigen, vectors = np.linalg.eigh(s.T@s)
    if eigen[0] <= 0:
        result[-2] = 4
        return result
    major, minor = FWHM*sig/np.sqrt(eigen)
    px, py = x0+sig*cx, y0+sig*cy
    half = np.linalg.norm(vectors*[major, minor], axis=1)*.5
    inside = ((px-left >= half[0]) and (py-top >= half[1])
              and (left+tile.shape[1]-1-px >= half[0]) and (top+tile.shape[0]-1-py >= half[1]))
    if not inside:
        result[-2] = 6
        return result
    j = objective.jac(fit.x)
    hess = j.T@j
    if np.linalg.matrix_rank(hess) < len(initial):
        result[-2] = 4
        return result
    rms = np.sqrt(np.mean(objective.error**2))
    cov = np.linalg.inv(hess)[4:6, 4:6]*sig**2*max(rms, noise)**2
    direction = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1])) % 180.
    result[6:-2] = [px, py, minor, major, direction, b+bx*cx+by*cy-a, a,
                    a/max(noise, rms), rms, np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1]), cov[0, 1]]
    result[-2] = 0
    return result


def process(task, input_root=ROOT/'input'):
    frame, cam = task
    start = perf_counter()
    image = read_gray(frame, cam, input_root)
    read = perf_counter()
    noise = noise_level(image)
    spots, threshold = seeds(image, noise)
    found = perf_counter()
    records = np.empty((len(spots), len(COLUMNS)))
    for i, seed in enumerate(spots):
        records[i] = localize(image, seed, noise)
    end = perf_counter()
    return frame, cam, noise, threshold, records, read-start, found-read, end-found
