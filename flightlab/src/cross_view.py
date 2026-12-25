"""用其他视角检验现有白点坐标。不改变身份、像素、时序或有效点数。"""
import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from back_edges import calibrate
from back_pose import conditioning, delta, fit_frame, pack, read, select, step
from body import centers, optimize, project, rigid, triangulate
from recording import Session, addline, now, save, table, ticks
from rig_refine import pose_init
from tracks import CAMS, FIRST, FRAMES, LAB, MARKS, validation_frames


def read_grid(path, obs):
    records = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if not r['第二版x']:
                continue
            key = (int(r['图片帧号']) - FIRST, CAMS.index(r['相机']), MARKS.index(r['身份']))
            if key in records or not 0 <= key[0] < len(FRAMES):
                raise ValueError('复核表有重复或非法编号')
            xy = np.array([float(r['第二版' + s]) for s in 'xy'])
            np.testing.assert_array_equal(xy, obs[key])
            ref = np.array([float(r['独立' + s]) if r['独立' + s] else np.nan for s in 'xy'])
            if np.isfinite(ref).any() != np.isfinite(ref).all():
                raise ValueError('亮度坐标不完整')
            gap = np.linalg.norm(ref - xy)
            if np.isfinite(gap):
                np.testing.assert_allclose(gap, float(r['第二版与独立距离_px']), atol=1e-9, rtol=0)
            status = ('无解' if not np.isfinite(gap) else '格外' if r['主域定位'] != '指定格内'
                      else '格内超过1' if gap > 1 else '格内不超过1')
            records[key] = (int(r['编号']), status, ref, gap)
    if set(records) != set(map(tuple, np.argwhere(np.isfinite(obs).all(-1)))):
        raise ValueError('白点与复核表键不一致')
    return records


def where_to_check(records):
    return sorted({(i, c) for (i, c, k), r in records.items() if r[1] != '格内不超过1'})


def new_shape(log, profiles, pairs):
    # 所有待检时刻均退出轮廓形状拟合。相机与机体白点模板保持原标定。
    with np.load(profiles) as raw:
        use = ~np.isin(raw['keys'][:, 0], [FRAMES[i] for i, c in pairs])
        keep = {k: raw[k] for k in ('pairs', 'inside', 'basis')}
        subset = {k: raw[k][use] for k in ('keys', 'profiles', 'grad', 'valid')}
    with (log.out / 'profiles.npz').open('xb') as f:
        np.savez_compressed(f, **keep, **subset)
    calibrate(log.out, log.out)
    path = log.out / 'lines.npz'
    np.testing.assert_array_equal(np.load(path)['keys'], subset['keys'])
    return pack(path)


def hold_edges(log, pairs, shape, poses, T, P, B):
    # 只在相邻时刻取初值。一个方向缺少两帧时照录，禁止改用本帧白点。
    n = len(FRAMES)
    trials = np.full((4, 2, n, 3, 4), np.nan)
    scores = np.full((4, 2, n), np.nan)
    geo = np.full((4, 2, n, 10), np.nan)
    support = np.zeros((4, 2, n, 4, shape[0].shape[0]), np.int32)
    stamp, clocks = ticks()
    t = clocks.mean(1)
    C = centers(T)
    with ThreadPoolExecutor(3) as pool:
        for a, (i, c) in enumerate(pairs):
            start = perf_counter()
            frame = int(FRAMES[i])
            cams = [d for d in range(len(CAMS)) if d != c]
            inputs = list(pool.map(read, [(frame, d) for d in cams]))
            images = {d: val[0] for d, val in zip(cams, inputs, strict=True)}
            read_s = perf_counter() - start
            for h, sign in enumerate((1, -1)):
                j, k = i - 2 * sign, i - sign
                if not 0 <= j < len(poses):
                    continue
                rate = (t[i] - t[k]) / (t[k] - t[j])
                seed = step(poses[k], delta(poses[j], poses[k]) * rate)
                fit = fit_frame(seed, images, T, P, shape)
                if fit is None:
                    continue
                A, cnt, raw, _ = fit
                if cnt[c].any() or np.any(raw[:, 0] == c) or not np.isfinite(A).all():
                    raise ArithmeticError('留机测量不成立')
                trials[c, h, i] = A
                support[c, h, i] = cnt
                geo[c, h, i] = conditioning(A, raw, T, P, shape, C)
                scores[c, h, i] = np.sum(raw[:, 8] / (1. + (raw[:, 7] / 1.35) ** 2))
            addline(log.art / '逐图留出.jsonl', dict(frame=frame, omitted=CAMS[c], cameras=[CAMS[d] for d in cams],
                    timestamp=int(stamp[i, c]), read_s=read_s, wall_s=perf_counter() - start, finished=now()))
            log.update(completed_images=a + 1)
    # 使用原版双向一致性及几何条件，保留全部候选及未通过状态。
    output = {}
    for c in range(4):
        path = log.out / f'omit_{CAMS[c]}.npz'
        test = np.array([i for i, d in pairs if d == c], dtype=int)
        with path.open('xb') as f:
            np.savez_compressed(f, trial=trials[c], support=support[c], geometry=geo[c], scores=scores[c],
                                samples_per_edge=shape[0].shape[1], T=T, P=P, body=B, frames=FRAMES,
                                target=np.isin(np.arange(n), test), seconds=perf_counter() - log.t0)
        picked = select(path)
        for i in test:
            proj = project(rigid(B, picked['candidate'][i]), T, P)[0][:, c]
            output[i, c] = (proj, bool(picked['valid'][i]), picked['position_difference_mm'][i],
                            picked['angle_difference_deg'][i])
    return output


def held_white(obs, T, P, B):
    # 三角测量不依赖机体尺寸。刚体测量仅在有确定初值、足够观测且雅可比满秩时独立报告。
    direct = np.full_like(obs, np.nan, dtype=float)
    template = np.full_like(direct, np.nan)
    flags = {}
    for c in range(4):
        other = obs.copy()
        other[:, c] = np.nan
        xyz, _ = triangulate(other.transpose(0, 2, 1, 3), T, P)
        direct[:, c] = project(xyz, T, P)[0][:, :, c]
        for i in np.flatnonzero(np.isfinite(obs[:, c, :, 0]).any(-1)):
            y = other[i]
            seen = np.isfinite(y[:, :, 0])
            if seen.sum() < 4 or seen.any(0).sum() < 3:
                flags[i, c] = '观测不足'
                continue
            try:
                start = pose_init(B, y, xyz[i], T, P)
            except ArithmeticError as exc:
                if str(exc) != '初始位姿不满足正深度条件':
                    raise
                flags[i, c] = '无正面初值'
                continue
            fit = optimize(B, y, T, P, start)
            if fit is None:
                flags[i, c] = '求解未通过'
                continue
            A = fit[0]
            if not np.all((centers(T)[seen.any(1)] - A[:, 3]) @ A[:, 2] < 0):
                flags[i, c] = '视向未通过'
                continue
            template[i, c] = project(rigid(B, A), T, P)[0][:, c]
            flags[i, c] = '已求解'
    return direct, template, flags


def compare(log, data, grid, edges):
    obs, T, P, B = [data[k] for k in ('obs', 'T', 'P', 'body')]
    direct, template, flags = held_white(obs, T, P, B)
    val = validation_frames()
    columns = '编号,帧号,相机,身份,留出时段,亮度检查,跟踪x,跟踪y,亮度x,亮度y,两中心差_px,其余同点机位数,刚体求解,轮廓复核,双向位置差_mm,双向角度差_deg'.split(',')
    methods = ['同点三角', '其余白点刚体', '其余三机轮廓']
    for name in methods:
        columns.extend([name + s for s in ('x', 'y', '到跟踪_px', '到亮度_px')])
    rows = []
    reasons = Counter()
    for key in sorted(grid):
        i, c, k = key
        ix, status, ref, gap = grid[key]
        v = obs[key]
        count = int(np.isfinite(obs[i, :, k, 0]).sum()) - 1
        reasons[status] += 1
        edge = np.full(2, np.nan)
        quality, mm, deg = '未测', np.nan, np.nan
        if (i, c) in edges:
            pred, stable, mm, deg = edges[i, c]
            edge = pred[k]
            quality = '通过' if stable else '未通过'
        row = [ix, FRAMES[i], CAMS[c], MARKS[k], int(val[i]), status, *v, *ref, gap, count, flags[i, c], quality, mm, deg]
        for q in (direct[key], template[key], edge):
            row.extend([*q, np.linalg.norm(q - v), np.linalg.norm(q - ref)])
        rows.append([None if isinstance(x, (float, np.floating)) and not np.isfinite(x) else x for x in row])
    table(log.art / '逐点留机对照.csv', columns, rows)
    def scores(items):
        result = dict(总数=len(items))
        for m, name in enumerate(methods):
            j = 18 + 4 * m
            use = [r for r in items if r[j] is not None]
            paired = [r for r in use if r[j+1] is not None]
            d = np.array([r[j] for r in use])
            metric = dict(可投影=len(use), 双中心均有解=len(paired),
                          跟踪较近=sum(bool(r[j] < r[j+1]) for r in paired),
                          亮度较近=sum(bool(r[j] > r[j+1]) for r in paired),
                          不超过1像素=int((d <= 1).sum()))
            if m == 2:
                metric['轮廓条件通过'] = sum(r[13] == '通过' for r in use)
            if len(d):
                metric['到跟踪中位_P95_最大'] = np.percentile(d, [50, 95, 100]).tolist()
            result[name] = metric
        return result
    suspects = [r for r in rows if r[5] != '格内不超过1']
    result = {'亮度状态': dict(reasons), '全部': scores(rows), '疑点': scores(suspects),
              '疑点留出时段': scores([r for r in suspects if r[4]]),
              '疑点且轮廓通过': scores([r for r in suspects if r[13] == '通过']),
              '同图对照': scores([r for r in rows if r[13] != '未测' and r[5] == '格内不超过1']),
              '差值超过10像素': scores([r for r in rows if r[10] is not None and r[10] > 10])}
    save(log.art / '留机汇总.json', result)
    with (log.art / '逐点留机对照.csv').open(encoding='utf-8-sig', newline='') as f:
        saved = list(csv.reader(f))
    if saved[0] != columns or saved[1:] != [['' if x is None else str(x) for x in row] for row in rows]:
        raise ValueError('逐点导出与计算结果不一致')
    log.update(export_complete=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('association', 'grid', 'profiles'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sources = {k: str(v.resolve(strict=True).relative_to(LAB)) for k, v in vars(args).items()}
    with np.load(args.association) as data:
        records = read_grid(args.grid, data['obs'])
        pairs = where_to_check(records)
        if not pairs:
            raise ValueError('没有需要留机核验的图像')
        with Session('cross_view', '白点与轮廓分开留机', len(pairs)) as log:
            save(log.out / 'configuration.json', dict(sources=sources, images=len(pairs),
                 note='按原亮度复核状态确定待检图，所有同图白点一起记录。轮廓只在当帧排除目标机，使用相邻时刻已有位姿作初值。'))
            with log.stage('shape'):
                shape = new_shape(log, args.profiles, pairs)
            with log.stage('three_camera_edges'):
                edges = hold_edges(log, pairs, shape, *(data[k] for k in ('poses', 'T', 'P', 'body')))
            with log.stage('independent_predictions'):
                compare(log, data, records, edges)


if __name__ == '__main__':
    main()
