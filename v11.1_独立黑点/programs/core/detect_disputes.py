"""v11.1 时间身份一致性评估。只读实测峰和既有匿名关系，没有分配、纠正或重建步骤。"""
from collections.abc import Mapping
import csv
from pathlib import Path

import numpy as np

from black_data import CAMERAS, WORK, holdout, report


# 链字段沿用 detect_links。未出现的身份和原始编号为 -1，未能检查的距离为 NaN。
_FIELDS = {
    'frame_a': '起帧', 'frame_b': '止帧', 'cam': '机位序号', 'held': '留出',
    'raw_a': '原峰甲', 'raw_b': '原峰乙', 'id_a': '甲身份', 'id_b': '乙身份',
    'switch': '匿名链接两端异标', 'competing': '同身份另有原峰',
    'appearance_conflict': '同标但外观倾向异源', 'cycle_left': '左三帧闭环',
    'cycle_right': '右三帧闭环', 'mutual': '外观双向互近', 'reliable': '闭环与互近',
    'motion_px': '仿射传递差_px', 'appearance_loglr': '同源对异源对数证据',
    'raw_a_next': '止帧甲身份原峰', 'raw_b_prev': '起帧乙身份原峰',
    'reversed_pair': '另有反向交叉链接', 'return_aba': '三帧异标后回到甲',
    'left_raw': '左邻匿名峰', 'right_raw': '右邻匿名峰',
    'link_mid_a': '匿名链甲中点差_px', 'link_mid_b': '匿名链乙中点差_px',
    'label_mid_a': '甲同身份中点差_px', 'label_mid_b': '乙同身份中点差_px',
    'gap_after_a': '甲身份下次观测前空帧', 'gap_before_b': '乙身份上次观测后空帧',
}
_LINK = ('frame_a', 'frame_b', 'cam', 'raw_a', 'raw_b', 'cycle_left', 'cycle_right',
         'cycle', 'mutual', 'reliable', 'motion_px', 'appearance_loglr')


def _join(links):
    parts = [links] if isinstance(links, Mapping) or hasattr(links, 'files') else list(links)
    if not parts:
        raise ValueError('至少需要一份 time_links 记录，可以为空列')
    batches = []
    for item in parts:
        d = {k: np.asarray(item[k]) for k in _LINK}
        if len({v.shape for v in d.values()}) != 1 or d['cam'].ndim != 1:
            raise ValueError('匿名关系各列必须等长且为一维')
        if (any(d[k].dtype.kind not in 'iu' or (d[k] < 0).any() for k in _LINK[:5])
                or any(d[k].dtype.kind != 'b' for k in _LINK[5:10])
                or not np.isfinite(d['motion_px']).all() or (d['motion_px'] < 0).any()
                or not np.isfinite(d['appearance_loglr']).all()):
            raise ValueError('链接编号、标志或证据值不合法')
        if (not np.array_equal(d['cycle'], d['cycle_left'] | d['cycle_right'])
                or not np.array_equal(d['reliable'], d['cycle'] & d['mutual'])):
            raise ValueError('闭环与外观标志不一致')
        batches.append(d)
    return batches[0] if len(batches) == 1 else {k: np.concatenate([d[k] for d in batches]) for k in _LINK}


def _check(pool, result, link):
    frames, ids, obs = (np.asarray(result[k]) for k in ('frames', 'ids', 'obs'))
    cameras = np.asarray(result['cameras']) if 'cameras' in result else np.arange(len(CAMERAS))
    if (frames.ndim != 1 or frames.dtype.kind not in 'iu' or not len(frames)
            or np.any(frames[1:] <= frames[:-1]) or not np.isin(frames, pool.frames).all()):
        raise ValueError('帧号未按所选时段递增排列')
    if (cameras.ndim != 1 or not len(cameras) or cameras.dtype.kind not in 'iu'
            or not np.isin(cameras, np.arange(len(CAMERAS))).all() or len(cameras) != len(np.unique(cameras))):
        raise ValueError('结果机位必须是唯一的机位序号')
    if (ids.ndim != 3 or ids.shape[:2] != (len(frames), len(CAMERAS)) or obs.shape != ids.shape+(2,)
            or ids.dtype.kind != 'i' or (ids < -1).any()):
        raise ValueError('原峰索引或像素维度错误')
    held = holdout(frames)
    if (pool.mode == 'development' and held.any()) or (pool.mode == 'holdout' and not held.all()):
        raise ValueError('候选用途与结果时段不一致')
    a, b, camera = (link[k] for k in ('frame_a', 'frame_b', 'cam'))
    if (not np.all(a+1 == b) or np.any(holdout(a) != holdout(b)) or not np.isin(a, frames).all()
            or not np.isin(b, frames).all() or not np.isin(camera, cameras).all()):
        raise ValueError('时间对应跨段、跨界或机位未获选择')
    seen = ids >= 0
    f, c, k = np.nonzero(seen)
    if not np.isin(c, cameras).all() or not np.isnan(obs[~seen]).all():
        raise ValueError('测量使用了请求以外的机位或缺失值不规范')
    measured = pool.locate(ids[seen])
    if (len(np.unique(measured)) != len(measured) or not np.array_equal(pool.frame[measured], frames[f])
            or not np.array_equal(pool.cam[measured], c) or not np.array_equal(pool.xy[measured], obs[seen])):
        raise ValueError('测量重用原峰或与原表记录不一致')
    endpoints = []
    for name, time in (('raw_a', a), ('raw_b', b)):
        rows = pool.locate(link[name])
        if (len(np.unique(rows)) != len(rows) or not np.array_equal(pool.frame[rows], time)
                or not np.array_equal(pool.cam[rows], camera)):
            raise ValueError('时间对应重用了峰号或与原始帧、机位不符')
        endpoints.append(rows)
    return frames.astype(int), cameras, ids, measured, f, c, k, *endpoints


def _history(frames, camera_count, identities, f, c, k, xy):
    # 同一机位和同一身份的前后观测仅在连续且用途相同的段内查询。
    cuts = (np.diff(frames) != 1) | (np.diff(holdout(frames)) != 0)
    segment = np.r_[0, np.cumsum(cuts)]
    key = (segment[f]*camera_count+c)*identities+k
    order = np.argsort(key, kind='stable')
    pairs = np.flatnonzero(np.diff(key[order]) == 0)
    i, j = order[pairs], order[pairs+1]
    before = np.full(len(f), -1, int)
    after = np.full(len(f), -1, int)
    gap = frames[f[j]]-frames[f[i]]-1
    before[j], after[i] = gap, gap
    mid = np.full(len(f), np.nan)
    # 按身份相邻排列，只有前后紧邻时刻均有测量时才可能成为三帧的中点。
    center = np.flatnonzero((before[order] == 0) & (after[order] == 0))
    mid[order[center]] = np.linalg.norm(xy[order[center]]-.5*(xy[order[center-1]]+xy[order[center+1]]), axis=1)
    return before, after, mid


def _lookup(keys, size):
    # 关联下标在 Pool 行空间中，而不是可能稀疏、跨批跳号的全局编号。
    index = np.full(size, -1, np.int32)
    index[keys] = np.arange(len(keys))
    return index


def _read(values, indices, missing):
    answer = np.full(len(indices), missing, dtype=values.dtype)
    ok = indices >= 0
    answer[ok] = values[indices[ok]]
    return answer


def _distribution(a):
    x = a[np.isfinite(a)]
    result = dict(total=len(a), checked=len(x), unavailable=len(a)-len(x))
    if len(x):
        result.update(median_px=float(np.median(x)), p95_px=float(np.percentile(x, 95)),
                      max_px=float(x.max()), within_one_px=int((x <= 1).sum()))
    return result


def _link_counts(mask, linked, switch):
    return dict(links=int(mask.sum()), labeled=int((mask & linked).sum()), differing=int((mask & switch).sum()))


def _gaps(before):
    lengths, counts = np.unique(before[before > 0], return_counts=True)
    return dict(first_in_segment=int((before < 0).sum()), consecutive=int((before == 0).sum()),
                after_gap=int(counts.sum()), missing_frames_histogram=dict(zip(map(str, lengths), counts.tolist())))


def evaluate_disputes(pool, solve, links):
    """只读检查。links 为完整的 time_links 返回值，或多个机位、时段不重叠的返回值列表。

    异标、交叉及往返均指匿名峰关系与解算编号的差异。没有外部身份真值。
    各项可以相交。测量统计覆盖解算实测，链接统计仅覆盖传入的匿名对应。
    """
    link = _join(links)
    frames, cameras, ids, measured, f, c, k, a, b = _check(pool, solve, link)
    before, after, mid = _history(frames, *ids.shape[1:], f, c, k, pool.xy[measured])
    n = len(pool.frame)
    cam = link['cam']
    ta = np.searchsorted(frames, link['frame_a'])
    raw_a, raw_b = pool.candidate_id[a].astype(int), pool.candidate_id[b].astype(int)
    obs_index = _lookup(measured, n)
    pa, pb = obs_index[a], obs_index[b]
    la, lb = _read(k, pa, -1), _read(k, pb, -1)
    paired = (la >= 0) & (lb >= 0)
    switch = paired & (la != lb)
    single = (la >= 0) ^ (lb >= 0)
    lr = link['appearance_loglr']
    conflict = paired & ~switch & (lr < 0)

    def assigned(label, t):
        found = label >= 0
        out = np.full(len(t), -1, int)
        out[found] = ids[t[found], cam[found], label[found]]
        return out

    a_next, b_prev = assigned(la, ta+1), assigned(lb, ta)
    competing = ((a_next >= 0) & (a_next != raw_b)) | ((b_prev >= 0) & (b_prev != raw_a))
    successors = _lookup(a, n)
    prev_edge, next_edge = _lookup(b, n)[a], successors[b]
    left, right = link['cycle_left'], link['cycle_right']
    if (not np.array_equal(left, _read(right, prev_edge, False))
            or not np.array_equal(right, _read(left, next_edge, False))):
        raise ValueError('三帧闭环缺少对应邻边，或左右证明不符')
    # 若两端异标，另查该帧对中是否存在从乙身份到甲身份的反向交叉。
    q = np.flatnonzero(switch & (a_next >= 0) & (b_prev >= 0))
    other = successors[pool.locate(b_prev[q])]
    crossed = np.zeros(len(a), bool)
    crossed[q] = _read(raw_b, other, -1) == a_next[q]
    third = _read(lb, next_edge, -1)
    triple = paired & right & (third >= 0)
    aba = switch & triple & (third == la)
    # 每条后继边至多一个。匿名链中点统计每个中心只计一次，用原始像素，不依赖位姿。
    has_next = next_edge >= 0
    link_mid_b = np.full(len(b), np.nan)
    coords = .5*(pool.xy[a[has_next]]+pool.xy[b[next_edge[has_next]]])
    link_mid_b[has_next] = np.linalg.norm(pool.xy[b[has_next]]-coords, axis=1)
    keep = switch | competing | conflict
    held = holdout(frames)
    data = dict(link, held=held[ta], id_a=la, id_b=lb, switch=switch, competing=competing,
                appearance_conflict=conflict, raw_a_next=a_next, raw_b_prev=b_prev,
                reversed_pair=crossed, return_aba=aba, left_raw=_read(raw_a, prev_edge, -1),
                right_raw=_read(raw_b, next_edge, -1), link_mid_a=_read(link_mid_b, prev_edge, np.nan),
                link_mid_b=link_mid_b, label_mid_a=_read(mid, pa, np.nan),
                label_mid_b=_read(mid, pb, np.nan), gap_after_a=_read(after, pa, -1),
                gap_before_b=_read(before, pb, -1))
    take = np.flatnonzero(keep)
    take = take[np.lexsort((raw_a[take], cam[take], ta[take]))]
    rows = {key: data[key][take] for key in _FIELDS}

    def group(frame_mask, cameras_in):
        lm = frame_mask[ta] & np.isin(cam, cameras_in)
        mm = frame_mask[f] & np.isin(c, cameras_in)
        groups = dict(cycle_left=left, cycle_right=right, cycle_both=left & right,
                      cycle=link['cycle'], mutual=link['mutual'], reliable=link['reliable'],
                      positive_lr=lr > 0, negative_lr=lr < 0, neutral_lr=lr == 0)
        counts = {key: _link_counts(lm & mask, paired, switch) for key, mask in groups.items()}
        def number(mask):
            return int((lm & mask).sum())

        adjacent = (np.diff(frames) == 1) & (held[:-1] == held[1:]) & frame_mask[1:] & frame_mask[:-1]
        return dict(frames=int(frame_mask.sum()), measurements=int(mm.sum()),
                    possible_frame_camera_pairs=int(adjacent.sum())*len(cameras_in),
                    represented_frame_camera_pairs=len(np.unique(ta[lm]*len(CAMERAS)+cam[lm])),
                    **_link_counts(lm, paired, switch), one_labeled=number(single),
                    neither_labeled=number(~paired & ~single), evidence=counts,
                    same_label_negative_lr=number(conflict), competing=number(competing),
                    crossed_links=number(crossed), labeled_cycle_triples=number(triple),
                    return_aba=number(aba), review_links=number(keep),
                    label_midpoint=_distribution(mid[mm]), anonymous_midpoint=_distribution(link_mid_b[lm]),
                    reappearance=_gaps(before[mm]))

    all_frames = np.ones(len(frames), bool)
    summary = dict(all=group(all_frames, cameras),
                   per_camera={CAMERAS[i]: group(all_frames, [i]) for i in cameras},
                   camera_index={CAMERAS[i]: int(i) for i in cameras},
                   notes=['时间链中的双证据项可参与身份分配。异标代表两种对应不一致，不能当成真实失配。',
                          'links 为传入的匿名链接数，labeled 为两端均有身份的链接数，differing 为其中异标数。证据分组有重叠。',
                          '待核链接是异标、同一身份在对帧另有原峰、同标但外观对数证据小于零三类的并集。交叉按边计数。',
                          'return_aba 在有三个身份的闭环中按起始边计一次。重现直方图按同机同身份两次观测之间的空帧数统计。',
                          '中点差取实测中心到前后紧邻帧中心均值的距离，加速度也会使其增大。匿名链按前一条边归属中心。',
                          '同身份中点与重现统计使用全部解算测量。身份及原峰从零编号，-1 及空白为不可查，段间不连。'])
    for name, select in [('development', ~held), ('holdout', held)]:
        if select.any():
            summary[name] = group(select, cameras) if not select.all() else dict(summary['all'])
    return summary, rows


def write_disputes(folder, summary, rows):
    """仅在本轮指定的结果目录中追加两份核查文件。"""
    path = Path(folder).resolve(strict=True)
    if not path.is_relative_to(WORK.resolve(strict=True)) or not path.is_dir():
        raise ValueError('结果目录必须在本轮工作区内')
    if set(rows) != set(_FIELDS) or any(v.shape != (summary['all']['review_links'],) for v in rows.values()):
        raise ValueError('待核明细列与计数不一致')
    table, stats = path/'时间身份待核.csv', path/'disputes.json'
    if table.exists() or stats.exists() or table.is_symlink() or stats.is_symlink():
        raise FileExistsError('时间身份核查文件已经存在')
    with table.open('x', encoding='utf-8-sig', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(_FIELDS.values())
        for values in zip(*(rows[key] for key in _FIELDS)):
            writer.writerow(['' if isinstance(v, np.floating) and np.isnan(v) else v for v in values])
    report(stats, summary)
