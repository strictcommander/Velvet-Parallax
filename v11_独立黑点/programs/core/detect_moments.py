"""全幅高斯差暗峰的批量光度矩定位，使用原图的带符号亮度亏损。"""
from time import perf_counter
import numpy as np

from detect_spots import read_gray, noise_level, seeds, COLUMNS, FWHM, ROOT


def inner(x, y):
    return np.einsum('ni,ni->n', x, y)


def solve(gray, spots, noise):
    # 将坐标除以种子尺度。输入为同一尺度的一批全幅候选。
    scale = spots[0, 2]
    radius = int(np.ceil(3*scale))
    grid = np.arange(-radius, radius+1, dtype=np.int32)
    yy, xx = np.meshgrid(grid, grid, indexing='ij')
    base = np.rint(spots[:, :2]).astype(np.int32)
    x = base[:, 0, None]+xx.ravel()
    y = base[:, 1, None]+yy.ravel()
    valid = (x >= 0) & (y >= 0) & (x < gray.shape[1]) & (y < gray.shape[0])
    # 画幅外位置的权重严格为零，不外推亮度。
    values = np.zeros_like(x, dtype=float)
    values[valid] = gray[y[valid], x[valid]]
    u = (x-spots[:, 0, None])/scale
    v = (y-spots[:, 1, None])/scale
    r2 = u*u+v*v
    ring = ((r2 >= 2.5**2) & valid).astype(float)
    matrix = np.empty((len(spots), 3, 3))
    matrix[:, 0, 0] = ring.sum(1)
    matrix[:, 0, 1] = matrix[:, 1, 0] = inner(ring, u)
    matrix[:, 0, 2] = matrix[:, 2, 0] = inner(ring, v)
    matrix[:, 1, 1] = inner(ring, u*u)
    matrix[:, 1, 2] = matrix[:, 2, 1] = inner(ring, u*v)
    matrix[:, 2, 2] = inner(ring, v*v)
    rhs = np.stack([inner(ring, values), inner(ring, values*u), inner(ring, values*v)], axis=1)
    usable = np.linalg.matrix_rank(matrix) == 3
    inv = np.zeros_like(matrix)
    inv[usable] = np.linalg.inv(matrix[usable])
    b, bx, by = np.einsum('nij,nj->in', inv, rhs)
    plane = b[:, None]+bx[:, None]*u+by[:, None]*v
    gaussian = np.exp(-.5*r2)*valid
    diff = plane-values
    weights = diff*gaussian
    total = weights.sum(1)
    records = np.full((len(spots), len(COLUMNS)), np.nan)
    records[:, :4] = spots
    records[:, -2:] = [1, 1]
    records[usable, -2] = 2
    # 质心比较项与非线性解用相同的非负灰度矩，主测量保留正负号，不将背景噪声截成正值。
    dark = np.maximum(weights, 0.)
    mass = dark.sum(1)
    sel = usable & (mass > 0)
    mz = np.column_stack((inner(dark, u), inner(dark, v)))
    records[sel, 4:6] = spots[sel, :2]+scale*mz[sel]/mass[sel, None]
    ids = np.flatnonzero(usable & (total > 0))
    if not len(ids):
        return records
    records[ids, -2] = 4
    m = np.column_stack((inner(weights, u), inner(weights, v)))[ids]/total[ids, None]
    ex, ey = m.T
    cxx = inner(weights, u*u)[ids]/total[ids]-ex*ex
    cyy = inner(weights, v*v)[ids]/total[ids]-ey*ey
    cxy = inner(weights, u*v)[ids]/total[ids]-ex*ey
    V = np.stack((cxx, cxy, cxy, cyy), axis=1).reshape(-1, 2, 2)
    eig, axes = np.linalg.eigh(V)
    # 对单位协方差的窗与未知高斯暗斑的乘积，有 V=(I+Σ⁻¹)⁻¹、m=(I−V)μ。
    # 只有 V 所有特征值严格介于 0 与 1 才存在有限、正定的斑点协方差。
    good = (eig[:, 0] > 0) & (eig[:, 1] < 1)
    ids, V, m, eig, axes = ids[good], V[good], m[good], eig[good], axes[good]
    if not len(ids):
        return records
    inverse = np.linalg.inv(np.eye(2)-V)
    mu = np.einsum('nij,nj->ni', inverse, m)
    pos = spots[ids, :2]+mu*scale
    diam = FWHM*scale*np.sqrt(eig/(1-eig))
    extent = .5*np.linalg.norm(axes*diam[:, None, :], axis=2)
    low = np.maximum(0, base[ids]-radius)
    high = np.minimum(np.array(gray.shape[::-1])-1, base[ids]+radius)
    records[ids, -2] = 6
    ok = np.all((low <= pos-extent) & (pos+extent <= high), axis=1)
    ids, V, m, eig, axes = ids[ok], V[ok], m[ok], eig[ok], axes[ok]
    inverse, mu, pos, diam = inverse[ok], mu[ok], pos[ok], diam[ok]
    if not len(ids):
        return records
    ux, uy = u[ids], v[ids]
    cx, cy = mu.T
    wx, wy = ux-cx[:, None], uy-cy[:, None]
    precision = np.linalg.inv(V)-np.eye(2)
    exponent = (precision[:, 0, 0, None]*wx*wx+2*precision[:, 0, 1, None]*wx*wy
                +precision[:, 1, 1, None]*wy*wy)
    shape = np.exp(-.5*exponent)*valid[ids]
    # 给定中心和形状后，振幅用原始灰度投影求最小二乘解。
    norms = inner(shape, shape)
    amplitude = np.divide(inner(shape, diff[ids]), norms, out=np.full(len(ids), np.nan), where=norms > 0)
    records[ids, -2] = 5
    ok = (amplitude > 0) & np.isfinite(amplitude)
    if not np.any(ok):
        return records
    ids, m, mu, pos, diam, axes = ids[ok], m[ok], mu[ok], pos[ok], diam[ok], axes[ok]
    inverse, shape, amplitude = inverse[ok], shape[ok], amplitude[ok]
    error = (diff[ids]-amplitude[:, None]*shape)*valid[ids]
    rms = np.sqrt(inner(error, error)/valid[ids].sum(1))
    records[ids, 6:8] = pos
    records[ids, 8:10] = diam
    records[ids, 10] = np.degrees(np.arctan2(axes[:, 1, 0], axes[:, 0, 0])) % 180.
    records[ids, 11] = b[ids]+bx[ids]*mu[:, 0]+by[ids]*mu[:, 1]-amplitude
    records[ids, 12] = amplitude
    records[ids, 13] = amplitude/np.maximum(rms, noise)
    records[ids, 14] = rms
    # 对矩反演式求导。亮度平面的回归与窗口使用同一批像元，导数同时计入这项关联。
    ux, uy = u[ids], v[ids]
    a, d = ux-m[:, 0, None], uy-m[:, 1, None]
    common = a*mu[:, 0, None]+d*mu[:, 1, None]
    da = ux-mu[:, 0, None]+a*common
    db = uy-mu[:, 1, None]+d*common
    grads = []
    for k in range(2):
        J = (inverse[:, k, 0, None]*da+inverse[:, k, 1, None]*db)*gaussian[ids]/total[ids, None]
        factors = np.stack([J.sum(1), inner(J, ux), inner(J, uy)], axis=1)
        coeff = np.einsum('ni,nij->nj', factors, inv[ids])
        grad = ((coeff[:, 0, None]+coeff[:, 1, None]*ux+coeff[:, 2, None]*uy)*ring[ids]-J)
        grads.append(grad*scale*np.maximum(noise, rms)[:, None])
    records[ids, 15] = np.sqrt(inner(grads[0], grads[0]))
    records[ids, 16] = np.sqrt(inner(grads[1], grads[1]))
    records[ids, 17] = inner(grads[0], grads[1])
    records[ids, -2] = 0
    return records


def moments(image, spots, noise):
    rows = np.empty((len(spots), len(COLUMNS)))
    # 逐尺度分批以限制工作内存，不更改候选顺序或有效性条件。
    for scale in np.unique(spots[:, 2]):
        ids = np.flatnonzero(spots[:, 2] == scale)
        batch = max(1, 65536//(2*int(np.ceil(3*scale))+1)**2)
        for k in range(0, len(ids), batch):
            ix = ids[k:k+batch]
            rows[ix] = solve(image, spots[ix], noise)
    return rows


def process(task, input_root=ROOT/'input'):
    frame, cam = task
    start = perf_counter()
    image = read_gray(frame, cam, input_root)
    read = perf_counter()
    noise = noise_level(image)
    spots, threshold = seeds(image, noise)
    found = perf_counter()
    records = moments(image, spots, noise)
    end = perf_counter()
    return frame, cam, noise, threshold, records, read-start, found-read, end-found
