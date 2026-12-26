"""v11.1 同机相邻暗斑的外观证据。训练使用匿名三帧闭环，不用姿态、位置先验或现成身份标签。"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import gammaln
from scipy.spatial.distance import cdist

from black_data import CAMERAS, holdout
from black_chains import isolated, temporal


def appearance_features(pool, rows):
    """长轴、面积、无向偏心率和亮度相关系数。图像上的位置不进入外观描述。"""
    rows = np.asarray(rows)
    if rows.ndim != 1 or rows.dtype.kind not in 'iu' or (rows < 0).any() or (rows >= len(pool.frame)).any():
        raise ValueError('暗峰行号必须有效')
    a, b = pool.minor[rows], pool.major[rows]
    angle = 2*np.deg2rad(pool.angle[rows])
    corr = pool.dark_corr[rows]
    if (a <= 0).any() or (b < a).any() or (corr < 0).any() or (corr > 1+1.e-10).any():
        raise ValueError('原始光度或椭圆超出物理范围')
    e = (b*b-a*a)/(b*b+a*a)
    return np.column_stack((np.log(b), np.log(a*b), e*np.cos(angle), e*np.sin(angle), corr))


def _student_t(x):
    # 采用方差存在的最小整数自由度，容许较大的曝光间外观改变。对固定零均值差分拟合尺度矩阵。
    dof = 3.
    n, dim = x.shape
    if n <= dim or not np.isfinite(x).all():
        raise ValueError('训练外观样本不足')
    scale = x.T@x/n
    for _ in range(256):
        np.linalg.cholesky(scale)
        q = np.einsum('ni,ij,nj->n', x, np.linalg.inv(scale), x)
        weight = (dof+dim)/(dof+q)
        updated = (x.T*weight)@x/n
        change = np.linalg.norm(updated-scale)/np.linalg.norm(scale)
        scale = updated
        if change < 1.e-9:
            break
    else:
        raise ArithmeticError('暗斑外观尺度拟合未收敛')
    np.linalg.cholesky(scale)
    constant = (gammaln((dof+dim)/2)-gammaln(dof/2)-dim/2*np.log(dof*np.pi)
                -.5*np.linalg.slogdet(scale)[1])
    return np.linalg.inv(scale), constant


def fit_temporal_appearance(triples):
    """输入匿名同机暗斑三帧的特征，形状为样本、三次曝光、特征分量。"""
    triples = np.asarray(triples, dtype=float)
    if (triples.ndim != 3 or triples.shape[1] != 3 or len(triples) <= triples.shape[2]
            or not np.isfinite(triples).all()):
        raise ValueError('需要完整且充分的三帧外观样本')
    prev, center, nxt = triples.transpose(1, 0, 2)
    reference = center.mean(0)
    populations = (center-reference, np.concatenate((center-prev, center-nxt)), center-(prev+nxt)/2)
    precision, constant = zip(*(_student_t(x) for x in populations))
    return dict(reference=reference, precision=np.stack(precision), constant=np.array(constant),
                samples=np.array(len(triples)), degrees=np.array(3.))


def _anonymous(task):
    rows, points = task

    def link(a, b):
        i, j, _ = temporal(points[a], points[b])
        return dict(zip(i.tolist(), j.tolist()))

    prev, nxt, direct = link(0, 1), link(1, 2), link(0, 2)
    return [(rows[0][i], rows[1][j], rows[2][nxt[j]])
            for i, j in prev.items() if j in nxt and direct.get(i) == nxt[j]]


def train_appearance(pool, frame_starts, mask, *, workers=1, cameras=None):
    """每个起始帧引出连续三帧。仅使用指定机位、指定开发帧内的候选。返回参数和闭环行号。"""
    frames = np.asarray(frame_starts)
    mask = np.asarray(mask)
    if frames.ndim != 1 or not len(frames) or frames.dtype.kind not in 'iu' or workers < 1:
        raise ValueError('训练起始帧或并行数无效')
    times = frames[:, None]+np.arange(3)
    if (np.unique(times).size != times.size or not np.isin(times, pool.frames).all()
            or holdout(times).any()):
        raise ValueError('训练三帧组不能重叠、越界或进入留出段')
    if mask.shape != pool.frame.shape or mask.dtype.kind != 'b':
        raise ValueError('候选掩码与原始表不符')
    cams = tuple(range(len(CAMERAS))) if cameras is None else tuple(cameras)
    if not cams or len(set(cams)) != len(cams) or any(c not in range(len(CAMERAS)) for c in cams):
        raise ValueError('训练机位无效')

    def tasks():
        for triple in times:
            for camera in cams:
                rows = []
                for frame in triple:
                    group = pool.group(frame, camera)
                    candidates = np.arange(group.start, group.stop)
                    rows.append(isolated(pool, candidates[mask[group]]))
                yield rows, [pool.xy[a] for a in rows]

    if workers == 1:
        matches = list(map(_anonymous, tasks()))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            matches = list(executor.map(_anonymous, tasks(), chunksize=8))
    rows = np.asarray([r for group in matches for r in group], dtype=int).reshape(-1, 3)
    if not len(rows) or np.unique(rows).size != rows.size:
        raise ValueError('没有闭环样本或观测被重复使用')
    x = appearance_features(pool, rows.ravel()).reshape(len(rows), 3, -1)
    return fit_temporal_appearance(x), rows


def temporal_matrix(bank, x, previous, following):
    """N 个候选和 M 个相邻身份的对数似然比。返回 N×M 分数和 M 个参照数。

    同机前后帧特征均为 M 行，未知整行 NaN。零参照的身份返回 NaN。
    分数只比较暗斑外观。未检测和遮挡的概率不在此模型中。
    """
    x, previous, following = (np.asarray(a, dtype=float) for a in (x, previous, following))
    center = bank['reference']
    if (x.ndim != 2 or previous.ndim != 2 or not np.isfinite(x).all() or previous.shape != following.shape
            or x.shape[1:] != center.shape or previous.shape[1:] != center.shape):
        raise ValueError('特征维数不一致或候选非有限')
    sides = np.stack((previous, following))
    known = np.isfinite(sides).all(2)
    if not (known | np.isnan(sides).all(2)).all():
        raise ValueError('同身份外观只能整行缺失')
    count = known.sum(0)
    total = np.nansum(sides, axis=0)
    Q, C = bank['precision'], bank['constant']
    nu = float(bank['degrees'])
    power = (nu+x.shape[1])/2
    y = x-center
    base = C[0]-power*np.log1p(np.einsum('ni,ij,nj->n', y, Q[0], y)/nu)
    scores = np.full((len(x), len(previous)), np.nan)
    for n in (1, 2):
        use = count == n
        if not use.any():
            continue
        # 白化后求欧氏平方距离，避免构造 N×M×D 的临时数组。
        h = np.linalg.cholesky(Q[n])
        q = cdist(x@h, (total[use]/n)@h, 'sqeuclidean')
        scores[:, use] = C[n]-power*np.log1p(q/nu)-base[:, None]
    return scores, count


def score_appearance(pool, bank, rows, previous_ids, following_ids):
    """同一帧同一机位的候选行号，对应前后紧邻帧的全局暗峰编号。-1 表示无观测。"""
    rows = np.asarray(rows)
    x = appearance_features(pool, rows)
    if not len(rows) or len(np.unique(pool.frame[rows])) != 1 or len(np.unique(pool.cam[rows])) != 1:
        raise ValueError('每次打分需要同一帧、同一机位的一组候选')
    frame = int(pool.frame[rows[0]])
    cam = pool.cam[rows[0]]

    def context(ids, t):
        ids = np.asarray(ids)
        if ids.ndim != 1 or ids.dtype.kind != 'i' or (ids < -1).any():
            raise ValueError('相邻观测编号无效')
        visible = ids >= 0
        table = np.full((len(ids), x.shape[1]), np.nan)
        if visible.any():
            i = pool.locate(ids[visible])
            if (np.any(pool.frame[i] != t) or np.any(pool.cam[i] != cam)
                    or len(i) != len(np.unique(i)) or holdout(t) != holdout(frame)):
                raise ValueError('参照必须来自同一时段的同机相邻帧且不能重复')
            table[visible] = appearance_features(pool, i)
        return table

    return temporal_matrix(bank, x, context(previous_ids, frame-1), context(following_ids, frame+1))
