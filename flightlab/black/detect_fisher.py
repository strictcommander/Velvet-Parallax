"""v11 按给定机位及观测编号，计算有限暗斑在原图中的局部可辨识性。"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from black_data import CAMERAS, ROOT, WORK, checked, holdout
from detect_background import cost, dot
from detect_spots import FWHM, read_gray

FIELDS = ('ridge_delta', 'radius95', 'sigma95_px')
CHI2_95 = -2.*np.log(.05)


def _photometry(image, seed, center, diam, angle, scale, corr, amp):
    # 与全幅测量共享矩形采样域。超出画幅部分没有像元，权重为零。
    r = int(np.ceil(3*scale))
    grid = np.arange(-r, r+1)
    xx, yy = np.meshgrid(grid, grid, indexing='xy')
    base = np.rint(seed).astype(int)
    x, y = base[:, 0, None]+xx.ravel(), base[:, 1, None]+yy.ravel()
    valid = (x >= 0) & (y >= 0) & (x < image.shape[1]) & (y < image.shape[0])
    n = valid.sum(1)
    x, y = np.where(valid, x, 0), np.where(valid, y, 0)
    x0 = (x-x.sum(1)[:, None]/n[:, None])*valid
    y0 = (y-y.sum(1)[:, None]/n[:, None])*valid
    xx, yy = dot(x0, x0), dot(y0, y0)

    # 矩形域中去均值的横纵坐标正交。消除局部照度、水平和竖直照度斜率。
    def detrend(z):
        values = z*valid
        mean = values.sum(1)/n
        return ((values-mean[:, None])*valid - (dot(values, x0)/xx)[:, None]*x0
                - (dot(values, y0)/yy)[:, None]*y0)

    target = detrend(image[y, x].astype(float))
    theta = np.deg2rad(angle)[:, None]
    cs, sn = np.cos(theta), np.sin(theta)
    width = diam/FWHM
    dx = x-center[:, 0, None]
    dy = y-center[:, 1, None]
    u = (cs*dx+sn*dy)/width[:, 0, None]
    v = (-sn*dx+cs*dy)/width[:, 1, None]
    ridge = -np.exp(-.5*u*u)
    spot = ridge*np.exp(-.5*v*v)

    def residual(profile):
        z = detrend(profile)
        energy = dot(z, z)
        gain = np.divide(np.maximum(dot(target, z), 0.), energy,
                         out=np.zeros_like(energy), where=energy > 0)
        error = target-gain[:, None]*z
        return gain, dot(error, error)

    gain, rss = residual(spot)
    line_gain, line_rss = residual(ridge)
    measured = np.sqrt(np.maximum(1-rss/dot(target, target), 0.))
    if not np.allclose(gain, amp, rtol=1.e-8, atol=1.e-6) or not np.allclose(measured, corr, rtol=1.e-8, atol=1.e-8):
        raise ArithmeticError('原图局部暗斑与候选的振幅或相关系数不一致')
    # 两种模型共用短轴和方向。无限暗线沿长轴没有中心，也没有有限宽度。
    # 使用与原静态判别相同的近似信息准则，两模型分别按 7 和 9 个参数计入代价。
    delta = cost(line_rss, n, np.where(line_gain > 0, 7, 3))-cost(rss, n, 9)

    # 照度面、振幅和形状均是干扰参数。形状用对称矩阵的三个分量以避免正圆处的角度退化。
    # 最后两列是中心在高斯主轴宽度坐标下的偏导，振幅因子在下面的协方差中还原。
    g = np.stack((valid, valid*dx/scale, valid*dy/scale, spot*valid, u*u*spot*valid,
                  u*v*spot*valid, v*v*spot*valid, u*spot*valid, v*spot*valid), axis=2)
    gram = g.transpose(0, 2, 1)@g
    ok = (np.linalg.matrix_rank(gram) == 9) & (n > 9) & (gain > 0)
    result = np.full((len(n), len(FIELDS)), np.nan)
    result[:, 0] = delta
    if ok.any():
        # 独立同方差像素模型的局部线性近似，灰度量化方差下界为 1/12。
        cov = np.linalg.inv(gram[ok])[:, 7:, 7:]
        variance = np.maximum(rss[ok]/(n[ok]-9), 1./12)/gain[ok]**2
        cov = cov*variance[:, None, None]
        pixels = cov*width[ok, :, None]*width[ok, None, :]
        # 同一二维置信椭圆分别与半高椭圆和一像素圆比较。
        result[ok, 1] = np.sqrt(CHI2_95*np.linalg.eigvalsh(cov)[:, 1])*2/FWHM
        result[ok, 2] = np.sqrt(CHI2_95*np.linalg.eigvalsh(pixels)[:, 1])
    if not np.isfinite(delta).all() or not np.isfinite(result[ok]).all():
        raise ArithmeticError('局部光度信息出现非有限量')
    return result


def _frame(task):
    f, camera, input_root, scale, seed, xy, diam, angle, corr, amplitude = task
    image = read_gray(f, camera, input_root)
    result = np.empty((len(xy), len(FIELDS)))
    for s in np.unique(scale):
        indices = np.flatnonzero(scale == s)
        size = max(1, 32768//(2*int(np.ceil(3*s))+1)**2)
        for start in range(0, len(indices), size):
            i = indices[start:start+size]
            result[i] = _photometry(image, seed[i], xy[i], diam[i], angle[i], s, corr[i], amplitude[i])
    return result


def _rows(pool, rows):
    rows = np.asarray(rows)
    if rows.ndim != 1 or (rows.size and rows.dtype.kind not in 'iu'):
        raise TypeError('必须提供一维候选行号')
    if not rows.size:
        return np.empty(0, dtype=np.int64)
    if rows.min() < 0 or rows.max() >= len(pool.frame):
        raise IndexError('观测行号越界')
    f, c = pool.frame[rows], pool.cam[rows]
    if not np.isin(f, pool.frames).all() or (c < 0).any() or (c >= len(CAMERAS)).any():
        raise ValueError('观测不属于允许的时段或相机')
    if pool.mode == 'development' and holdout(f).any() or pool.mode == 'holdout' and not holdout(f).all():
        raise ValueError('候选时段与已声明的用途不一致')
    return rows


def fisher_metrics(pool, rows, *, input_root=ROOT/'input', workers=1):
    """只读取请求行所在的图像。同帧同机读取一次，支持任意顺序和重复行。"""
    rows = _rows(pool, rows)
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('工作进程数必须是正整数')
    if not len(rows):
        return np.empty((0, len(FIELDS)))
    keys, inverse = np.unique(rows, return_inverse=True)
    # Pool 内行号依次按帧、机位、原始峰编号排列。
    f, c = pool.frame[keys], pool.cam[keys]
    splits = np.nonzero((f[1:] != f[:-1]) | (c[1:] != c[:-1]))[0]+1
    groups = np.split(keys, splits)
    root = Path(input_root).resolve(strict=True)

    def jobs():
        for i in groups:
            j = i[0]
            diam = np.column_stack((pool.minor[i], pool.major[i]))
            yield (int(pool.frame[j]), int(pool.cam[j]), root, pool.scale[i], pool.xy_seed[i],
                   pool.xy[i], diam, pool.angle[i], pool.dark_corr[i], pool.dark_amplitude[i])

    if workers == 1:
        values = list(map(_frame, jobs()))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(groups))) as executor:
            values = list(executor.map(_frame, jobs()))
    return np.concatenate(values, axis=0)[inverse]


def observable(values):
    """几何隔离和身份匹配由调用方决定。局部不可辨识的行保留在原位置。"""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != len(FIELDS):
        raise ValueError('光度信息的列数不符')
    delta, radius95, sigma95 = values.T
    return (delta > 0) & (radius95 < 1) & (sigma95 <= 1)


def fisher_mask(pool, rows, *, input_root=ROOT/'input', workers=1):
    """返回与 rows 等长的布尔向量，不更改候选表和坐标。"""
    return observable(fisher_metrics(pool, rows, input_root=input_root, workers=workers))


def write_fisher(path, pool, rows, *, input_root=ROOT/'input', workers=1):
    """在本轮新文件中保存光度信息，按唯一原始候选编号升序存储。"""
    path = Path(path)
    if not path.parent.resolve(strict=True).is_relative_to(WORK.resolve(strict=True)) or path.suffix != '.npz':
        raise ValueError('原图光度结果必须位于本次独立工作区')
    if path.exists():
        raise FileExistsError(path)
    keys = np.unique(_rows(pool, rows))
    values = fisher_metrics(pool, keys, input_root=input_root, workers=workers)
    with path.open('xb') as fp:
        np.savez_compressed(fp, source=str(pool.folder), cameras=CAMERAS, candidate_id=pool.candidate_id[keys],
                            frame=pool.frame[keys], cam=pool.cam[keys], xy=pool.xy[keys], fields=FIELDS, values=values)
    return observable(values)[np.searchsorted(keys, _rows(pool, rows))]


def read_fisher(path, pool, rows):
    """严格核对同一来源、相机顺序、候选编号与原始坐标，缺项直接报错。"""
    rows = _rows(pool, rows)
    with np.load(checked(path), allow_pickle=False) as z:
        if (str(z['source']) != str(pool.folder) or tuple(z['cameras']) != CAMERAS
                or tuple(z['fields']) != FIELDS):
            raise ValueError('光度表和候选来源、相机或字段不符')
        keys = z['candidate_id']
        ids = pool.candidate_id[rows]
        i = np.searchsorted(keys, ids)
        if (np.any(np.diff(keys) <= 0) or np.any(i == len(keys)) or not np.array_equal(keys[i], ids)
                or not np.array_equal(z['frame'][i], pool.frame[rows])
                or not np.array_equal(z['cam'][i], pool.cam[rows])
                or not np.array_equal(z['xy'][i], pool.xy[rows])):
            raise ValueError('光度表未覆盖请求的原始峰号或图像坐标')
        return observable(z['values'][i])
