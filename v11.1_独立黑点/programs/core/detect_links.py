"""v11.1 同机暗峰时间对应。相邻与隔帧位置互检后，独立计算原始椭圆外观互检。"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.distance import cdist

from black_chains import isolated, temporal
from black_data import CAMERAS, blocks, holdout
from black_link import view
from detect_appearance import appearance_features, train_appearance


def _inputs(pool, frames, cameras, mask, workers):
    frames = np.asarray(frames)
    if (frames.ndim != 1 or not len(frames) or frames.dtype.kind not in 'iu'
            or np.any(frames[1:] <= frames[:-1]) or not np.isin(frames, pool.frames).all()):
        raise ValueError('帧号必须递增且属于当前候选范围')
    cams = tuple(range(len(CAMERAS))) if cameras is None else tuple(cameras)
    if (not len(cams) or len(set(cams)) != len(cams)
            or any(not isinstance(c, (int, np.integer)) or c not in range(len(CAMERAS)) for c in cams)):
        raise ValueError('请求机位无效')
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError('工作进程数必须为正整数')
    if mask is None:
        # 不读取请求以外的机位或时刻的任何候选特征。
        mask = np.zeros(len(pool.frame), bool)
        for f in frames:
            for c in cams:
                s = pool.group(f, c)
                mask[s] = pool.dark_corr[s] > .90
    elif mask.shape != pool.frame.shape or mask.dtype.kind != 'b':
        raise ValueError('候选选择必须是与 Pool 等长的布尔数组')
    return frames.astype(int), cams, mask


def train_banks(pool, frames, cameras=None, *, mask=None, workers=1):
    """逐机独立建立外观分布，返回可直接 np.savez_compressed 的数组字典。

    只接受开发帧，按连续段从首帧开始划分不重叠三帧。每个机位保存训练使用的全局峰号。
    """
    if holdout(np.asarray(frames)).any():
        raise ValueError('外观训练不得读取留出时段')
    frames, cams, mask = _inputs(pool, frames, cameras, mask, workers)
    starts = np.concatenate([s[:len(s)//3*3:3] for s in blocks(frames)])
    if not len(starts):
        raise ValueError('每机训练至少需要完整连续的三帧')
    result = dict(version=np.array('v11.1'), cameras=np.asarray(cams, int), train_frames=frames)
    for c in cams:
        bank, rows = train_appearance(pool, starts, mask, workers=workers, cameras=(c,))
        if np.any(pool.cam[rows] != c) or not np.isin(pool.frame[rows], frames).all():
            raise ArithmeticError('训练出现越界观测')
        result[f'camera_{c}'] = np.array(CAMERAS[c])
        result[f'triplets_{c}'] = pool.candidate_id[rows]
        result.update({f'{k}_{c}': v for k, v in bank.items()})
    return result


def camera_bank(bank, camera):
    """提取单机参数。支持训练返回值和只读 np.load 的文件。"""
    if (str(bank['version']) != 'v11.1' or camera not in bank['cameras']
            or str(bank[f'camera_{camera}']) != CAMERAS[camera] or holdout(bank['train_frames']).any()):
        raise ValueError('外观参数版本、机位或训练时段不符')
    keys = ('reference', 'precision', 'constant', 'samples', 'degrees')
    model = {key: bank[f'{key}_{camera}'] for key in keys}
    if (model['reference'].shape != (5,) or model['precision'].shape != (3, 5, 5)
            or model['constant'].shape != (3,) or not all(np.isfinite(v).all() for v in model.values())
            or int(model['samples']) <= 5 or float(model['degrees']) <= 0):
        raise ValueError('外观参数形状或数值无效')
    return model


def _appearance(bank, x, y, i, j):
    # 不使用位置或身份。比较同一机位两帧内全部被准入暗峰的白化特征距离。
    Q, C = bank['precision'], bank['constant']
    nu = float(bank['degrees'])
    power = (nu+x.shape[1])/2
    factor = np.linalg.cholesky(Q[1])
    distance = cdist(x@factor, y@factor, 'sqeuclidean')
    mutual = ((distance.argmin(1)[i] == j) & (distance.argmin(0)[j] == i)
              & ((distance == distance.min(0)).sum(0)[j] == 1)
              & ((distance == distance.min(1)[:, None]).sum(1)[i] == 1))

    def marginal(values):
        v = values-bank['reference']
        d = np.einsum('ni,ij,nj->n', v, Q[0], v)
        return C[0]-power*np.log1p(d/nu)

    # 同点假设使用相邻帧差分密度，异点假设使用各自的边缘密度。
    # 双向条件对数似然比的均值不含先验，也不是已标定的匹配概率。
    same = C[1]-power*np.log1p(distance[i, j]/nu)
    other = .5*(marginal(x[i])+marginal(y[j]))
    return mutual, same, other


def _pair(task):
    step, a, b, model = task
    row_a, xy_a, x = a
    row_b, xy_b, y = b
    i, j, residual = temporal(xy_a, xy_b)
    appearance = _appearance(model, x, y, i, j) if step == 1 and len(i) else None
    return step, row_a[i], row_b[j], residual, appearance


def time_links(pool, P, frames, cameras=None, *, mask=None, workers=1, bank=None):
    """返回相邻原图候选的一对一对应及两种证据，绝不重写观测坐标或身份。

    P 按机位索引给出九参数，显式传 None 时使用原图像素估计运动。
    有留出帧时必须提供单独开发阶段的 bank。只在连续且同属开发或留出的一段内配对。
    cycle 是经相邻和隔帧两条路径到同一峰的三帧闭环，mutual 是同机外观双向唯一最近。
    motion_px 为仿射传递误差，使用 P 时以去畸变视角和几何平均焦距换算为像素。
    输出包含所有相邻候选对应，reliable 只标记两证据共同支持的项。
    """
    if bank is None and holdout(np.asarray(frames)).any():
        raise ValueError('含留出帧时只能使用开发时段预先训练的参数')
    frames, cams, mask = _inputs(pool, frames, cameras, mask, workers)
    if bank is None:
        bank = train_banks(pool, frames, cams, mask=mask, workers=workers)
    models = {c: camera_bank(bank, c) for c in cams}

    def group(frame, c):
        s = pool.group(frame, c)
        all_rows = np.arange(s.start, s.stop)
        rows = isolated(pool, all_rows[mask[s]])
        xy = pool.xy[rows]
        if P is not None:
            params = np.asarray(P[c], float)
            if params.shape != (9,) or not np.isfinite(params).all() or not (params[:2] > 0).all():
                raise ValueError('指定机位的镜头参数不合法')
            xy = view(xy, params)
        return rows, xy, appearance_features(pool, rows)

    def tasks():
        for part in blocks(frames):
            for c in cams:
                earlier = []
                for frame in part:
                    current = group(frame, c)
                    for step, left in enumerate(reversed(earlier), 1):
                        yield step, left, current, models[c]
                    earlier = [*earlier[-1:], current]

    def collect(results):
        pairs = []
        forward, backward, skip = {}, {}, {}
        for step, a, b, motion, evidence in results:
            if not len(a):
                continue
            if step == 2:
                skip.update(zip(a.tolist(), b.tolist()))
            else:
                forward.update(zip(a.tolist(), b.tolist()))
                backward.update(zip(b.tolist(), a.tolist()))
                pairs.append((a, b, motion, *evidence))
        if not pairs:
            return tuple(np.empty(0, dtype=d) for d in (int, int, float, bool, float, float, bool, bool))
        a, b, motion, mutual, same, other = (np.concatenate(v) for v in zip(*pairs))
        before = np.fromiter((skip.get(backward.get(i)) == j for i, j in zip(a, b)), bool, len(a))
        after = np.fromiter((i in skip and skip[i] == forward.get(j) for i, j in zip(a, b)), bool, len(a))
        return a, b, motion, mutual, same, other, before, after

    if workers == 1:
        values = collect(map(_pair, tasks()))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            values = collect(executor.map(_pair, tasks(), chunksize=8))
    a, b, motion, mutual, same, other, left, right = values
    if (not np.array_equal(pool.cam[a], pool.cam[b]) or not np.all(pool.frame[b] == pool.frame[a]+1)
            or np.any(holdout(pool.frame[a]) != holdout(pool.frame[b]))
            or len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b)):
        raise ArithmeticError('时间对应跨界或重用了同一方向的候选')
    cycle = left | right
    return dict(raw_a=pool.candidate_id[a], raw_b=pool.candidate_id[b],
                frame_a=pool.frame[a], frame_b=pool.frame[b], cam=pool.cam[a],
                cycle_left=left, cycle_right=right, cycle=cycle, mutual=mutual, reliable=cycle & mutual,
                motion_px=motion, log_same=same, log_other=other, appearance_loglr=same-other)
