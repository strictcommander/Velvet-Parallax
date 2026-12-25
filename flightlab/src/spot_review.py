"""按固定帧、相机和物理身份核对两版白点，留机预测与亮度测量分开显示。"""
import argparse
import base64
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from body import project, triangulate
from build_view import getj, serialize, SRC
from cross_view import read_grid
from recording import Session, save, table
from spot_optics import window
from tracks import FRAMES, CAMS, MARKS, LAB, FIRST, legacy, validation_frames


def xy(a):
    return a.tolist() if np.isfinite(a).all() else None


def fixed_predictions(obs, T, P):
    # 每次从几何求解中排除整台相机，不用已知姿态或机体尺寸约束坐标。
    target = np.isfinite(obs[..., 0])
    result = np.full_like(obs, np.nan, dtype=float)
    for c in range(len(CAMS)):
        other = obs.transpose(0, 2, 1, 3).copy()
        other[:, :, c] = np.nan
        pos, _ = triangulate(other, T, P)
        pixels, depth = project(pos, T, P)
        valid = target[:, c] & (target.sum(1) >= 3)
        if not np.all(depth[:, :, c][valid] > 0):
            raise ArithmeticError('三角测量深度异常')
        result[:, c][valid] = pixels[:, :, c][valid]
    return result


def summary(a, use):
    d = a[use & np.isfinite(a)]
    if not len(d):
        return dict(n=0)
    return dict(n=len(d), median=float(np.median(d)), p95=float(np.percentile(d, 95)),
                maximum=float(d.max()), rms=float(np.mean(d*d)**.5), within1=int((d <= 1).sum()))


def run(log, old, new, grid, edges):
    with log.stage('交叉预测'):
        with np.load(old/'association.npz') as a, np.load(new/'association.npz') as b:
            for key in ('T', 'P', 'body'):
                np.testing.assert_array_equal(a[key], b[key])
            X, Y, T, P = a['obs'], b['obs'], b['T'], b['P']
        np.testing.assert_array_equal(np.isfinite(X), np.isfinite(Y))
        with np.load(old/'artifacts/world.npz') as w, np.load(new/'artifacts/world.npz') as u:
            np.testing.assert_array_equal(w['stamp'], u['stamp'])
            stamp, time = u['stamp'], u['t']
            repro = [z['reprojection'].transpose(0, 2, 1) for z in (w, u)]
        records = read_grid(grid, X)
        ok = np.isfinite(X[..., 0])
        checks = np.full_like(X, np.nan)
        inside = np.zeros_like(ok)
        cells, proof = {}, {}
        with grid.open(encoding='utf-8-sig', newline='') as fp:
            for row in csv.DictReader(fp):
                ix = int(row['编号'])
                if ix in cells:
                    raise ValueError('重复编号')
                cells[ix] = [int(row['格列']), int(row['格行'])]
        with edges.open(encoding='utf-8-sig', newline='') as fp:
            for row in csv.DictReader(fp):
                key = (int(row['帧号'])-FIRST, CAMS.index(row['相机']), MARKS.index(row['身份']))
                if key in proof or int(row['编号']) != records[key][0]:
                    raise ValueError('轮廓复核与白点不对应')
                proof[key] = row
        if set(proof) != set(records):
            raise ValueError('留机核验未覆盖所有记录')
        for key, (_, status, ref, _) in records.items():
            checks[key] = ref
            inside[key] = status in ('格内超过1', '格内不超过1')
        old4, old5 = legacy('v4'), legacy('v5')
        predictions = [fixed_predictions(z, T, P) for z in (X, Y)]
        delta = lambda a, b: np.linalg.norm(a - b, axis=-1)
        metrics = {}
        for j, z in enumerate((X, Y)):
            d = delta(checks, z)
            metrics[j] = {'重投影': repro[j], '同点留机': delta(predictions[j], z),
                          '光度': d, '格内光度': np.where(inside, d, np.nan),
                          'v4': delta(old4, z), 'v5': delta(old5, z)}
        for name in metrics[0]:
            np.testing.assert_array_equal(np.isfinite(metrics[0][name]), np.isfinite(metrics[1][name]))
        v = validation_frames()
        report = {}
        for label, use in (('全部', ok), ('留出', ok & v[:, None, None]),
                           ('标定段', ok & ~v[:, None, None])):
            report[label] = {'点数': int(use.sum())}
            for j, ver in enumerate(('v8.4', 'v8.10')):
                report[label][ver] = {k: summary(a, use) for k, a in metrics[j].items()}
    with log.stage('原图核验'):
        imgs, rows = [], []
        tags = Counter()
        for idx, key in enumerate(sorted(records)):
            i, c, k = key
            ix, status, ref, gap = records[key]
            r = proof[key]
            cell = cells[ix]
            oldpos, position = X[key], Y[key]
            dist = metrics[1]['光度'][key]
            mode = ('独立未解' if not np.isfinite(dist) else '中心格外' if not inside[key]
                    else '格内超过 1 px' if dist > 1 else '格内一致')
            rowtags = []
            for name, title in [('重投影', '重投影超 1'), ('同点留机', '留机超 1')]:
                if metrics[1][name][key] > 1:
                    rowtags.append(title)
                if metrics[0][name][key] > 1 and metrics[1][name][key] <= 1:
                    rowtags.append(name+'降至 1 内')
            if mode != '格内一致':
                rowtags.append(mode)
            if mode == '格内一致' and status == '格内超过1':
                rowtags.append('格内降至 1 内')
            if any(metrics[1][name][key] > 1 for name in ('v4', 'v5')):
                rowtags.append('与旧标注差超 1')
            vals = [float(m[name][key]) if np.isfinite(m[name][key]) else None
                    for name in metrics[0] for m in metrics.values()]
            edge = None
            if r['其余三机轮廓x']:
                edge = [float(r['其余三机轮廓'+a]) for a in 'xy']
            row = [ix, FRAMES[i], CAMS[c], MARKS[k], stamp[i, c], time[i], int(v[i]), *cell, mode,
                   *oldpos, *position, *[float(z) if np.isfinite(z) else None for z in ref],
                   *vals, r['轮廓复核'], *(edge if edge is not None else [None, None]),
                   float(np.linalg.norm(position-edge)) if edge is not None else None]
            rows.append(row)
            if rowtags:
                # 窗口锚定到旧版冻结的网格，不能随新版定位变化。
                raw, origin = window(CAMS[c], int(FRAMES[i]), cell[0]*64, cell[1]*64)
                success, buf = cv2.imencode('.png', raw)
                if not success:
                    raise IOError('无法保存证据')
                np.testing.assert_array_equal(cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE), raw)
                tags.update(rowtags)
                imgs.append(dict(index=ix, frame=int(FRAMES[i]), camera=CAMS[c], marker=MARKS[k], kind=mode,
                    tags=rowtags, point=xy(position), old=xy(oldpos), ref=xy(ref), predicted=xy(predictions[1][key]),
                    edge=edge, edgeCheck=r['轮廓复核'], dist=vals[5], pairs=vals, cell=cell,
                    origin=origin.tolist(), size=list(raw.shape[::-1]), time=float(time[i]), holdout=bool(v[i]),
                    image=base64.b64encode(buf).decode('ascii')))
            if (idx+1) % 128 == 0:
                log.update(completed_images=idx+1)
        header = '编号,帧号,相机,身份,设备时钟,相对秒,留出时段,格列,格行,格内光度判断,旧x,旧y,新x,新y,光度x,光度y'.split(',')
        header.extend(ver+'_'+name+'_px' for name in metrics[0] for ver in ('v8.4','v8.10'))
        header.extend(['三机轮廓条件','轮廓预测x','轮廓预测y','轮廓距新版_px'])
        table(log.art/'全部白点误差表.csv', header, rows)
        report['局部图'] = len(imgs)
        report['分组'] = dict(tags)
        save(log.art/'白点精度.json', report)
    with log.stage('回放数据复核'):
        template = (SRC/'spot_review.html').read_text()
        payload = dict(n=len(rows), images=imgs, stats=report)
        if template.count('/*ROWS*/null') != 1:
            raise ValueError('缺少唯一的数据入口')
        dest = log.art/'白点原图复核.html'
        with dest.open('x') as fp:
            fp.write(template.replace('/*ROWS*/null', serialize(payload)))
        result = json.loads(dest.read_text().split('const pack=',1)[1].split(';\n',1)[0])
        if result != payload or len({q['index'] for q in imgs}) != len(imgs):
            raise ValueError('原图证据写入异常')
        with (log.art/'全部白点误差表.csv').open(encoding='utf-8-sig', newline='') as fp:
            data = list(csv.reader(fp))
        if data[0] != header or data[1:] != [['' if x is None else str(x) for x in r] for r in rows]:
            raise ValueError('证据表写入异常')
        save(log.out/'verification_complete.json', dict(passed=len(imgs)+len(rows),failed=0))
        log.update(completed_images=len(rows), export_complete=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('old','new','grid','edges'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    inputs = {k: str(path.resolve(strict=True).relative_to(LAB)) for k, path in vars(a).items()}
    with Session('spot_review', '两版同点复核', int(getj(a.new/'export_complete.json')['identified'])) as session:
        save(session.out/'configuration.json', inputs)
        run(session, a.old, a.new, a.grid, a.edges)
