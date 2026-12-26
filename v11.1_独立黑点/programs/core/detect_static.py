"""v11.1 对冻结的全幅暗峰计算背景证据，不生成掩膜，也不修改亚像素观测。"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from detect import ROOT, CAMS, CHINA, now, save, held, new_result
from detect_background import FIELDS, compare, indicators, validate_path
from detect_spots import read_gray

VERSION = 'v11.1_静态暗峰对照'


def worker(job):
    f, c, path, batch, input_root = job
    start = perf_counter()
    im = read_gray(f, c, input_root)
    t = perf_counter()
    scores = compare(im, c, path, *batch)
    return f, c, scores, t-start, perf_counter()-t


def load_source(src):
    src = src.resolve(strict=True)
    if not src.is_relative_to(ROOT/'flightlab'/'work'/'black11') or not src.is_dir():
        raise ValueError('只接受本次全图测量的结果目录')
    done = json.loads((src/'pipeline_complete.json').read_text())
    cfg = json.loads((src/'configuration.json').read_text())
    if not done['completed'] or done['version'] != 'v11.1_全幅暗斑' or cfg['cameras'] != list(CAMS):
        raise ValueError('前级测量未完成或相机顺序不一致')
    with np.load(src/'artifacts'/'candidates.npz', allow_pickle=False) as fp:
        data = {key: fp[key] for key in fp.files}
    tasks = list(zip(data['index_frame'].tolist(), data['index_cam'].tolist()))
    if tasks != [(f, c) for f in cfg['frames'] for c in range(len(CAMS))]:
        raise ValueError('图像清单未覆盖完整的输入帧')
    if not np.array_equal(data['index_holdout'], held(data['index_frame'])):
        raise ValueError('留出标志错误')
    if len(data['frame']) != done['candidates'] or len(tasks) != done['images']:
        raise ValueError('图像或候选记录不完整')
    return data, tasks, cfg


def jobs(x, tasks, reference, input_root):
    for t, (f, c) in enumerate(tasks):
        start, count = x['index_start'][t], x['index_count'][t]
        s = slice(start, start+count)
        if not np.all((x['frame'][s] == f) & (x['cam'][s] == c)):
            raise ValueError('候选与图像清单不一致')
        d = np.column_stack((x['minor'][s], x['major'][s]))
        batch = (x['xy_seed'][s], x['xy'][s], d, x['angle'][s], x['scale'][s], x['fit_ok'][s])
        yield f, c, reference, batch, input_root


def run(src, reference, workers, destination=None, input_root=ROOT/'input'):
    input_root = Path(input_root).resolve(strict=True)
    reference = validate_path(reference)
    if destination is not None:
        root = Path(destination).resolve().parent
        if src.resolve(strict=True).parent != root or reference.parent != root:
            raise ValueError('完整运行须使用同一新目录内的原始候选和独立场景')
    data, tasks, cfg = load_source(src)
    if destination is not None and Path(cfg["input_root"]).resolve(strict=True) != input_root:
        raise ValueError("原图读取路径与当前批次输入不一致")
    at = now()
    stamp = datetime.now(CHINA).strftime('%Y%m%d_%H%M%S_%f')
    prefix = f"frame_{tasks[0][0]:06d}-frame_{tasks[-1][0]:06d}"
    out = new_result(VERSION, f"{prefix}_{VERSION}_{cfg['method']}_{cfg['mode']}_{stamp}", destination)
    art, logs = out/'artifacts', out/'background'
    art.mkdir(parents=True)
    logs.mkdir()
    save(out/'configuration.json', dict(version=VERSION, source=str(src.resolve()), background=str(reference),
         cameras=CAMS, input_root=str(input_root), frames=cfg['frames'], mode=cfg['mode'], method=cfg['method'], workers=workers,
         definition='比较同一局部原始灰度上的信息准则。要求暗斑优于照明平面并优于静态 A，同位置静态 B 仅作复核。',
         notes='拟合增益非负。暗斑形状由上游估计，信息准则采用相应的九参数近似。分数是模型间证据，不能替代物理身份判定。'))
    print(at, out, flush=True)
    clock = perf_counter()
    counts = []
    scores = np.empty((len(data['frame']), len(FIELDS)))
    with (logs/'events.jsonl').open('x', encoding='utf-8') as stream:
        def event(stage, **kw):
            record = dict(stage=stage, time=now(), elapsed=perf_counter()-clock,
                          completed_images=len(counts), expected_images=len(tasks), **kw)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
            stream.flush()
            print(record, flush=True)
        try:
            event('背景复核开始')
            with (art/'逐图静态比较.csv').open('x', encoding='utf-8-sig', newline='') as fp:
                writer = csv.writer(fp)
                writer.writerow(['帧号', '相机', '留出', '原始候选', '定位成功', 'A新暗峰', 'B新暗峰',
                                 '两组共同', '读图秒', '比较秒', '汇集北京时间'])
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    for i, (f, c, s, read, compare_s) in enumerate(pool.map(worker, jobs(data, tasks, reference, input_root))):
                        start, count = data['index_start'][i], data['index_count'][i]
                        if tasks[i] != (f, c) or len(s) != count:
                            raise ValueError('静态复核的帧序或计数不一致')
                        scores[start:start+count] = s
                        a, b = indicators(s)
                        counts.append(int(a.sum()))
                        writer.writerow([f, CAMS[c], int(held(f)), count, np.isfinite(s[:, 0]).sum(),
                                         a.sum(), b.sum(), (a & b).sum(), read, compare_s, now()])
                        if i % 32 == 0 or i == len(tasks)-1:
                            fp.flush()
                            event('背景比较', frame=f, cam=c, selected=counts[-1])
            elapsed = perf_counter()-clock
            if len(tasks) != len(counts) or not np.array_equal(np.isfinite(scores[:, 0]), data['fit_ok']):
                raise ArithmeticError('背景证据覆盖不完整')
            a, b = indicators(scores)
            counts = np.array(counts, dtype=np.int64)
            if counts.sum() != int(a.sum()):
                raise ArithmeticError('逐图候选数不一致')
            event('保存并核对')
            evidence = {name: scores[:, j] for j, name in enumerate(FIELDS)}
            np.savez_compressed(art/'background_scores.npz', **evidence, primary=a, replicate=b)
            subset = {k: (v if k.startswith('index_') else v[a]) for k, v in data.items()}
            subset.update(candidate_id=np.flatnonzero(a), index_count=counts, index_start=np.cumsum(counts)-counts,
                          replicate=b[a])
            subset.update({k: v[a] for k, v in evidence.items()})
            np.savez_compressed(art/'candidates.npz', **subset)
            with np.load(art/'candidates.npz', allow_pickle=False) as fp:
                for k in subset:
                    if not np.array_equal(fp[k], subset[k], equal_nan=True):
                        raise ArithmeticError(f'背景复核逐项读回不一致 {k}')
                if not np.array_equal(fp['xy'], data['xy'][fp['candidate_id']]):
                    raise ArithmeticError('背景对照改变了原图中心')
            with np.load(art/'background_scores.npz', allow_pickle=False) as fp:
                if not np.array_equal(fp['primary'], a) or not np.array_equal(fp['replicate'], b):
                    raise ArithmeticError('全体背景证据回读不一致')
            report = dict(version=VERSION, completed=True, started=at, finished=now(),
                          images=len(tasks), frames=len(cfg['frames']), raw=len(a), fitted=int(data['fit_ok'].sum()),
                          candidates=int(a.sum()), replicate=int(b.sum()), both=int((a & b).sum()),
                          empty_images=int((counts == 0).sum()), comparison_seconds=elapsed,
                          wall_seconds=perf_counter()-clock)
            save(out/'pipeline_complete.json', report)
            event('完成', report=report)
        except BaseException as exc:
            event('失败', error=str(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('background', type=Path)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=4)
    parser.add_argument('--output', type=Path, help='新建的完整结果目录，不能与之前结果重名')
    parser.add_argument('--input', type=Path, default=ROOT/'input', help='多机图像与采集清单根目录')
    args = parser.parse_args()
    run(args.source, args.background, args.workers, args.output, args.input)
