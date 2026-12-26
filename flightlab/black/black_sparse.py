"""在稀疏实测视角上以构型三角形的三边检索同一批物理点。"""
import numpy as np
from black_affine import AffineIndex
from black_chains import isolated
from black_metric import StereoIndex
from black_rank import evaluate as score_views
from black_motion import same_pose, same_profile
from black_replay import run_section
from black_data import blocks


class SparseReference:
    """对遮挡后仍共同可见的一组建图身份，按三维和二维两种不变量生成初值。"""
    def __init__(self, T, P, shape, labels, *, length, pixel, candidates=12):
        self.labels = np.asarray(labels, int)
        if (len(np.unique(self.labels)) != len(self.labels) or len(self.labels) < 7
                or np.any(self.labels < 0) or np.any(self.labels >= len(shape))):
            raise ValueError('共视身份集合不完整')
        self.T, self.P = T, P
        self.body = shape[self.labels]
        self.length, self.pixel = length, pixel
        self.candidates = candidates
        self.labels_local = np.arange(len(self.body))
        self.index = StereoIndex(self.body, self.labels_local)
        # 降为二维只用于生成候选。最终指派和解算仍用原三维坐标。
        origin = self.body-self.body.mean(0)
        _, _, V = np.linalg.svd(origin, full_matrices=False)
        self.plane = AffineIndex(origin @ V[:2].T, self.labels_local)

    def search(self, pool, frame, cameras, rows, policy):
        views = pool.views(self.T, self.P, frame, mask=rows, cameras=cameras, scale=policy.scale)
        votes = np.zeros(len(self.T), int)
        options = []
        if len(cameras) >= 2:
            H, meta = self.index.search(views, self.pixel, self.length)
            if len(H):
                bound = score_views(views, self.body, H, policy.radius)
                order = np.argsort(bound, kind='stable')
                for j in order[:self.candidates]:
                    if np.isfinite(bound[j]):
                        options.append(H[j])
        for k in cameras:
            indices = isolated(pool, pool.select(frame, cameras=(k,), mask=rows))
            if len(indices) < 7:
                continue
            H, info = self.plane.register(pool.xy[indices], k, self.T, self.P, self.body,
                                          policy.tolerance, policy.descriptor)
            votes[k] = info['strong']
            options.extend(H)
        return options, votes


def decide(left, right, scene, policy):
    """比较两方向的初值所收敛的解。保留真实测量分歧，近似等价的解不重复计分。"""
    total = left['seconds']+right['seconds']
    if left['frame'] != right['frame']:
        raise ValueError('正反序帧号不一致')
    if 'pose' not in left and 'pose' not in right:
        item = dict(left, status=left['status']+' / '+right['status'], seconds=total)
        return item
    if 'pose' not in left or 'pose' not in right:
        single, route = (right, '反序') if 'pose' not in left else (left, '正序')
        return dict(single, route=route+single['route'], seconds=total)
    better, other = (left, right) if left['score'] <= right['score'] else (right, left)
    spread = float(other['score']-better['score'])
    equivalent = same_profile if policy.profile else same_pose
    same = equivalent(scene, scene.body, better, other, policy.scale**2)
    if not same and spread <= policy.margin:
        return dict(status='正反序存在竞争解', frame=left['frame'], seconds=total,
                    route='双向检验', votes=better['votes'], gap=spread,
                    tested=left['tested']+right['tested'], proposed=better['proposed'],
                    alternatives=left['alternatives']+right['alternatives']+1)
    return dict(better, route='双向检验'+better['route'], seconds=total,
                ambiguous=better['ambiguous'] | (better['ids'] != other['ids']),
                gap=min(better['gap'], spread) if not same else better['gap'])


def combine(pool, section, cameras, scene, policy, search, measured, backward=False):
    if backward:
        raise ValueError('双向模式已包含反序')
    inputs = (pool, section, cameras, scene, policy, search, measured)
    cold = {}
    forward = run_section(*inputs, cold=cold)
    backward_rows = run_section(*inputs, backward=True, cold=cold)
    return [decide(a, b, scene, policy) for a, b in zip(forward, backward_rows)]


def expand_result(entry, scene, full):
    """将只在共视点上求得的对应还原为全局身份列。未参与者必须缺测。"""
    out = dict(entry, route='共视三点 · '+entry['route'])
    if 'pose' in entry:
        for name, missing in [('ids', -1), ('obs', np.nan), ('ambiguous', False)]:
            arr = entry[name]
            v = np.full((len(scene.T), len(full))+arr.shape[2:], missing, dtype=arr.dtype)
            v[:, scene.labels] = arr
            out[name] = v
    return out


def sections(pool, section, cameras, scene, policy, search, measured, backward=False):
    """分开记录大构型和局部共视面可以观测的时刻。每个未建立的区间都独立定位。"""
    basic = combine(pool, section, cameras, scene, policy, search, measured, backward)
    if scene.sparse is None:
        return basic
    gaps = np.asarray([row['frame'] for row in basic if 'pose' not in row], int)
    if not len(gaps):
        return basic
    index = {r['frame']:i for i, r in enumerate(basic)}
    for interval in blocks(gaps):
        branch = combine(pool, interval, cameras, scene.sparse, scene.sparse_policy, search, measured)
        for candidate in branch:
            ix = index[candidate['frame']]
            prior = basic[ix]
            nxt = expand_result(candidate, scene.sparse, scene.body)
            nxt['seconds'] += prior['seconds']
            if 'pose' not in candidate:
                nxt['status'] = prior['status']+'，共视面 '+candidate['status']
            basic[ix] = nxt
    return basic
