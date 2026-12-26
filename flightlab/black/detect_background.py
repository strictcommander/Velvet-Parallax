"""全图暗峰的独立静态背景检验。候选位置和形状在本阶段开始前冻结。"""
from functools import lru_cache
from pathlib import Path
import json
import cv2
import numpy as np

from detect_spots import CAMS, WIDTH, HEIGHT, FWHM, ROOT

FIELDS = ('plane_delta', 'static_a_delta', 'static_b_delta', 'dark_corr', 'static_a_corr',
          'static_b_corr', 'dark_amplitude')


def validate_path(path):
    folder = Path(path).resolve(strict=True)
    if not folder.is_relative_to(ROOT/'flightlab'/'work'/'black11'):
        raise ValueError('静态图必须来自本轮独立标定')
    done = json.loads((folder/'pipeline_complete.json').read_text())
    if done['stage'] != 'complete':
        raise ValueError('静态场景尚未完成')
    cfg = json.loads((folder/'configuration.json').read_text())
    allowed = {f for f in range(135, 871) if (f-135)//16 % 5 != 2}
    a, b = set(cfg['subset_A']), set(cfg['subset_B'])
    if not a or not b or a & b or not (a | b) <= allowed or set(cfg['calibration_indices']) != allowed:
        raise ValueError('静态背景分组不符或引用了留出时段')
    return folder


@lru_cache(maxsize=8)
def static(path, cam):
    planes = []
    for suffix in ('A', 'B'):
        img = cv2.imread(str(path/f'{CAMS[cam]}_{suffix}.png'), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape != (HEIGHT, WIDTH):
            raise ValueError('静态灰度图缺失或形状不符')
        planes.append(img)
    return planes


def dot(a, b):
    return np.einsum('ni,ni->n', a, b)


def cost(rss, n, dim):
    # 高斯噪声下的信息准则。量化随机误差的方差下界为 1/12 灰度平方。
    variance = np.maximum(rss/n, 1./12)
    return n*np.log(variance)+rss/variance+dim*np.log(n)


def test_batch(image, backgrounds, seed, center, diam, angle, scale):
    radius = int(np.ceil(3*scale))
    grid = np.arange(-radius, radius+1, dtype=np.int32)
    yy, xx = np.meshgrid(grid, grid, indexing='ij')
    origin = np.rint(seed).astype(np.int32)
    x = origin[:, 0, None]+xx.ravel()
    y = origin[:, 1, None]+yy.ravel()
    valid = (x >= 0) & (y >= 0) & (x < image.shape[1]) & (y < image.shape[0])
    n = valid.sum(1)
    x, y = np.where(valid, x, 0), np.where(valid, y, 0)
    # 每个采样域是原始矩形与画幅的交。水平和竖直坐标中心化后互相正交。
    u = (x-x.sum(1)[:, None]/n[:, None])*valid
    v = (y-y.sum(1)[:, None]/n[:, None])*valid
    uu, vv = dot(u, u), dot(v, v)

    def remove_plane(values):
        level = values*valid
        return ((level-level.sum(1)[:, None]/n[:, None])*valid
                -(dot(level, u)/uu)[:, None]*u-(dot(level, v)/vv)[:, None]*v)

    # 静态模型允许相同局部纹理经历光照增益和斜坡变化。
    # 新暗斑模型在同一个原图矩形中测量，局部斜坡相同，方向、轴长和中心来自已冻结的候选。
    target = remove_plane(image[y, x].astype(float))
    null = dot(target, target)
    null_cost = cost(null, n, 3)

    def evaluate(profile, dim):
        template = remove_plane(profile)
        energy = dot(template, template)
        cross = np.maximum(dot(target, template), 0.)
        gain = np.divide(cross, energy, out=np.zeros_like(cross), where=energy > 0)
        # 非负增益的精确最小二乘。增益为零时静态纹理退化为纯光照平面。
        rss = np.maximum(0., null-cross*gain)
        corr = np.sqrt(np.divide(cross*gain, null, out=np.zeros_like(null), where=null > 0))
        return cost(rss, n, np.where(gain > 0, dim, 3)), corr, gain

    a = np.radians(angle)[:, None]
    dx = x-center[:, 0, None]
    dy = y-center[:, 1, None]
    sx = (np.cos(a)*dx+np.sin(a)*dy)*FWHM/diam[:, 0, None]
    sy = (np.cos(a)*dy-np.sin(a)*dx)*FWHM/diam[:, 1, None]
    # 与平面相比，新暗斑额外计入振幅、二维中心、两个轴长和方向共六个自由度。
    dark_cost, correlation, amplitude = evaluate(-np.exp(-.5*(sx*sx+sy*sy)), 9)
    a_cost, a_score, _ = evaluate(backgrounds[0][y, x].astype(float), 4)
    b_cost, b_score, _ = evaluate(backgrounds[1][y, x].astype(float), 4)
    return np.column_stack((null_cost-dark_cost, a_cost-dark_cost, b_cost-dark_cost,
                            correlation, a_score, b_score, amplitude))


def compare(image, cam, folder, seeds, center, diam, angle, scale, valid):
    reference = static(folder, cam)
    out = np.full((len(valid), len(FIELDS)), np.nan)
    for s in np.unique(scale[valid]):
        ids = np.flatnonzero((scale == s) & valid)
        batch = max(1, 65536//(2*int(np.ceil(3*s))+1)**2)
        for k in range(0, len(ids), batch):
            ix = ids[k:k+batch]
            out[ix] = test_batch(image, reference, seeds[ix], center[ix], diam[ix], angle[ix], s)
    if not np.isfinite(out[valid]).all() or np.isfinite(out[~valid]).any():
        raise ArithmeticError('背景评测与原始候选不一致')
    return out


def indicators(scores):
    # A 为开发时段的静态对照；B 使用与 A 不重叠的采集图，只报告独立复测的一致性。
    a = (scores[:, 0] > 0) & (scores[:, 1] > 0)
    b = (scores[:, 0] > 0) & (scores[:, 2] > 0)
    return a, b
