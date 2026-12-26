"""从原始暗峰逐帧解算刚体。每段独立开始，未解帧断开身份传递，所有状态均输出。"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from black_affine import AffineIndex
from black_atlas import Atlas
from black_chains import isolated
from black_data import CAMERAS, FRAMES, blocks, holdout
from black_evidence import coincidence
from black_motion import forward, proposals_from_labels, reobserve, solve_hypotheses
from calib_optics import project
from rigid_bundle import transform


@dataclass(frozen=True)
class Policy:
    """相同实验的多机、留机和留段均使用同一规则。"""
    minimum: int = 6
    radius: float = 8.
    scale: float = 1.
    tolerance: float = 10.
    descriptor: float = .21
    margin: float = 9.21
    alpha: float = .01
    correlation: float = .88
    conditional: bool = False
    profile: bool = False

    def __post_init__(self):
        if (self.minimum < 4 or min(self.radius, self.scale, self.tolerance, self.descriptor) <= 0
                or not 0. < self.alpha < 1. or not -1. <= self.correlation <= 1. or self.margin < 0):
            raise ValueError('解算参数无效')


class Reference:
    """仅使用独立黑点建图阶段的开发帧。没有相机图像、白点、机身形状或帧号查询。"""
    def __init__(self, T, P, body, exemplars):
        self.T, self.P, self.body = T, P, body
        if (len(T) != len(CAMERAS) or len(P) != len(T) or not np.isfinite(body).all()
                or not exemplars or np.any(holdout([s.frame for s in exemplars]))):
            raise ValueError('黑点构型或建图视角不正确')
        self.exemplars = list(exemplars)
        self.indices = [AffineIndex(item.coordinates, item.labels) for item in exemplars]

    def search(self, pool, frame, cameras, rows, policy):
        poses = []
        strength = np.zeros(len(self.T), int)
        for k in cameras:
            obs = isolated(pool, pool.select(frame, cameras=(k,), mask=rows))
            if len(obs) < 7:
                continue
            for model in self.indices:
                options, data = model.register(pool.xy[obs], k, self.T, self.P, self.body,
                                              policy.tolerance, policy.descriptor)
                poses.extend(options)
                strength[k] = max(strength[k], data['strong'])
        return poses, strength


def prepare_reference(d, training, policy, stride=8):
    """选择开发区实测身份数最多的单视角作为局部仿射检索索引。"""
    bank = Atlas()
    bank.extend(training, d['P'], d['frames'], d['associations'],
                training.dark_corr > policy.correlation, stride=stride)
    if not bank.views:
        raise ValueError('没有可见的开发段视角')
    item = max(bank.views, key=lambda s:len(s.labels))
    bank.views = [item]
    return bank


def hypothesis(pool, frame, cameras, scene, policy, search, measured, history):
    """相邻帧可提供初值。位姿只由当前时刻的黑点观测估计，没有时间平滑项。"""
    T, P, body = scene.T, scene.P, scene.body
    votes = np.zeros(len(T), int)
    continuity = np.full((len(T), len(body)), -1, int)
    if len(history) == 2:
        name = '逐帧重测'
        options = [forward(history[0]['pose'], history[1]['pose'])]
    elif len(history) == 1:
        name = '邻域传递'
        continuity, obs = reobserve(pool, frame, history[0], cameras, P, search)
        options = proposals_from_labels(body, T, P, obs, cameras, policy.tolerance)
    else:
        name = '全图重识别'
        options, votes = scene.search(pool, frame, cameras, search, policy)
    views = pool.views(T, P, frame, mask=measured, cameras=cameras, scale=policy.scale)
    chosen = solve_hypotheses(views, body, options, policy.radius, policy.minimum,
                              policy.margin, variance=policy.scale**2, profile=policy.profile)
    meta = dict(frame=frame, route=name, votes=votes, tested=chosen['tested'],
                gap=chosen.get('gap', np.nan), status=chosen['status'],
                alternatives=chosen.get('alternatives', 0), proposed=chosen.get('n', 0))
    if 'pose' not in chosen:
        return meta
    table = coincidence(views, body, chosen, policy.radius)
    meta['evidence'] = table
    factor = 1.
    support = table[:, 3].min()
    if policy.conditional:
        # 两种构型、两个时序方向、拟合前和拟合后。初值的试验次数与全图搜索分开计算。
        factor = 8.
        if len(history) == 2:
            _, pred_ids, pred_obs = views.assign(body, options[0], policy.radius)
            fixed = dict(pose=options[0], ids=pred_ids, obs=pred_obs)
            before = coincidence(views, body, fixed, policy.radius, predetermined=True)
            meta['initial_evidence'] = before
            support = min(support, before[:, 3].min())
    if support > np.log10(policy.alpha/(len(FRAMES)*factor)):
        meta['status'] = '无法排除偶然重合'
        return meta
    tested = (continuity >= 0) & (chosen['ids'] >= 0)
    meta['continuity_count'] = int(tested.sum())
    meta['continuity_conflict'] = int(((continuity != chosen['ids']) & tested).sum())
    for field in ('pose', 'obs', 'ids', 'ambiguous', 'iterations', 'score'):
        meta[field] = chosen[field]
    return meta


def run_section(pool, frames, cameras, scene, policy, search, measured, *, backward=False, cold=None):
    """遇到留出边界、时间不连续或任何未解状态立即断开。"""
    frames = np.asarray(frames, int)
    if len(blocks(frames)) != 1 or not np.isin(frames, pool.frames).all():
        raise ValueError('本段不连续、跨越留出或超出读取范围')
    history, outputs = [], []
    for f in (frames[::-1] if backward else frames):
        t = perf_counter()
        # 同一相机组、同一构型、同一时段内，没有历史输入时正反方向的定位问题完全相同。
        if not history and cold is not None and int(f) in cold:
            fit = dict(cold[int(f)])
        else:
            fit = hypothesis(pool, int(f), cameras, scene, policy, search, measured, history)
            if not history and cold is not None:
                cold[int(f)] = dict(fit)
        fit['seconds'] = perf_counter()-t
        outputs.append(fit)
        if 'pose' in fit:
            history = history[-1:]+[fit]
        else:
            history = []
    return outputs[::-1] if backward else outputs


def pack(outputs, scene, cameras):
    n = len(outputs)
    dims = (n, len(scene.T), len(scene.body))
    result = dict(body=scene.body, T=scene.T, P=scene.P, cameras=np.asarray(cameras, int),
                  frames=np.asarray([s['frame'] for s in outputs], int),
                  pose=np.full((n, 3, 4), np.nan), ids=np.full(dims, -1, np.int64),
                  obs=np.full(dims+(2,), np.nan), ambiguous=np.zeros(dims, bool),
                  evidence=np.full((n, 4, 4), np.nan), initial_evidence=np.full((n, 4, 4), np.nan))
    for key in ('route', 'status', 'seconds', 'tested', 'proposed', 'alternatives', 'gap', 'votes'):
        result[key] = np.asarray([s[key] for s in outputs])
    for key in ('score', 'iterations', 'continuity_count', 'continuity_conflict'):
        result[key] = np.asarray([s.get(key, np.nan) for s in outputs])
    for i, row in enumerate(outputs):
        for key in ('pose', 'ids', 'obs', 'ambiguous', 'evidence', 'initial_evidence'):
            if key in row:
                result[key][i] = row[key]
    result['reason'] = np.char.add(np.char.add(result['route'], ' · '), result['status'])
    return result


def replay(pool, scene, cameras, policy, *, measured=None, backward=False):
    cameras = tuple(cameras)
    if (not cameras or not set(cameras).issubset(range(len(scene.T)))
            or len(cameras) != len(set(cameras))):
        raise ValueError('机位选择错误')
    allowed = np.isin(pool.cam, cameras)
    search = np.zeros(len(allowed), bool)
    search[allowed] = pool.dark_corr[allowed] > policy.correlation
    if measured is None:
        measured = search
    if (measured.shape != allowed.shape or measured.dtype.kind != 'b'
            or np.any(measured & ~allowed)):
        raise ValueError('逐帧求解不能读取被留相机的观测')
    outputs = []
    for section in blocks(pool.frames):
        outputs.extend(run_section(pool, section, cameras, scene, policy, search, measured,
                                   backward=backward))
    result = pack(outputs, scene, cameras)
    pool.validate(pool.frames, result['ids'], result['obs'])
    return result


def diagnostics(solution):
    obs, xyz = solution['obs'], transform(solution['pose'], solution['body'])
    uv = project(xyz, solution['T'], solution['P'])[0].swapaxes(1, 2)
    error = np.linalg.norm(uv-obs, axis=-1)
    used = solution['ids'] >= 0
    if not np.isfinite(error[used]).all():
        raise ValueError('测得的黑点缺少有效重投影')
    return error
