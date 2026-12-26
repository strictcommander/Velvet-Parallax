"""v11 封存后的多机原片抽查。只读本轮结果和封存中登记的原图。"""
import argparse
from base64 import b64encode
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from black_data import ROOT, WORK, FRAMES, checked, load, holdout, report, stamp, camera_names
from calib_optics import camera_frame, project
from rigid_bundle import transform, ensure_rotation


FIXED = (135, 167, 231, 263, 264, 265, 346, 394, 484, 528, 550, 711, 713, 725, 796, 870)
WIDTH, HEIGHT, TILE = 4096, 3000, 41
WORLD = ('frames', 'cameras', 'ids', 'associations', 'obs', 'body', 'pose', 'T', 'P',
         'ambiguous', 'solved', 'holdout')
INDEPENDENT = ('frames', 'ids', 'observed', 'n_other_views', 'projected_direct', 'projected_rigid',
               'error_direct', 'error_rigid', 'conflict', 'assigned_elsewhere')


def _sealed(root):
    """先检查封存与本轮目录。相机顺序只认本轮记录，不依赖外部环境变量。"""
    file = checked(root/'封存.json')
    if file.parent != root:
        raise ValueError('封存不属于当前目录')
    record = json.loads(file.read_text(encoding='utf-8'))
    settings = record['protocol']['settings']
    cameras = camera_names(settings['cameras'])
    if (record['version'] != 'v11' or not record['sealed']
            or record['images'] != len(cameras)*len(FRAMES)
            or not np.array_equal(settings['holdout'], FRAMES[holdout(FRAMES)])
            or (ROOT/record['result']).resolve() != root/'纯黑点成果'):
        raise ValueError('封存与本轮根目录、机位或时段不一致')
    src = (ROOT/record['input_root']).resolve(strict=True)
    if not src.is_dir() or not src.is_relative_to(ROOT):
        raise ValueError('原图根目录越界')
    return record, cameras, src


def _read(root, cameras):
    def read(file, keys):
        if checked(file) != file:
            raise ValueError('核对文件不能指向其他目录')
        return load(file, fields=keys)
    base = root/'纯黑点成果'
    w = read(base/'全段世界坐标.npz', WORLD)
    d = read(base/'独立留机'/'留机独立观测.npz', INDEPENDENT)
    k = len(w['ids'])
    shape = (len(FRAMES), len(cameras), k)
    if (not np.array_equal(w['frames'], FRAMES) or not np.array_equal(d['frames'], FRAMES)
            or not np.array_equal(w['holdout'], holdout(FRAMES)) or not np.array_equal(w['cameras'], cameras)
            or k == 0 or w['ids'].dtype.kind != 'U' or len(np.unique(w['ids'])) != k
            or w['ids'].shape != (k,) or w['body'].shape != (k, 3) or not np.isfinite(w['body']).all()
            or w['pose'].shape != (len(FRAMES), 3, 4) or w['solved'].dtype.kind != 'b'
            or len(w['T']) != len(cameras) or w['ambiguous'].shape != shape
            or d['assigned_elsewhere'].shape != shape or d['conflict'].shape != shape
            or d['n_other_views'].shape != shape):
        raise ValueError('封存帧、相机或身份维度有误')
    camera_frame(w['T'], w['P'])
    solved = w['solved']
    if (not np.array_equal(solved, np.isfinite(w['pose']).all((1, 2)))
            or not np.isnan(w['pose'][~solved]).all()
            or not np.array_equal(solved, (w['associations'] >= 0).any((1, 2)))):
        raise ValueError('位姿状态与观测不一致')
    ensure_rotation(w['pose'][solved, :, :3])
    for raw, xy in [(w['associations'], w['obs']), (d['ids'], d['observed'])]:
        ok = raw >= 0
        if (raw.shape != shape or raw.dtype.kind != 'i' or np.any(raw < -1)
                or xy.shape != shape+(2,) or not np.isnan(xy[~ok]).all()
                or not np.isfinite(xy[ok]).all() or np.any(xy[ok] < 0) or np.any(xy[ok] >= [WIDTH, HEIGHT])
                or len(np.unique(raw[ok])) != ok.sum()):
            raise ValueError('原始测量、像素或编号异常')
    for key in ('direct', 'rigid'):
        pred, err = d['projected_'+key], d['error_'+key]
        if (pred.shape != shape+(2,) or err.shape != shape or np.isinf(pred).any()
                or not np.array_equal(np.isfinite(pred[..., 0]), np.isfinite(pred[..., 1]))
                or not np.allclose(np.linalg.norm(d['observed']-pred, axis=-1), err,
                                   equal_nan=True, rtol=0., atol=1e-8)):
            raise ValueError('留机误差无法从独立实测与预测复算')
    return w, d


def _sample(w, d, cameras):
    # 同值取帧号小者，再按身份顺序。没有可核实的预测时明确空缺。
    frames = set(FIXED)
    peaks = []
    for c, name in enumerate(cameras):
        for mode, model in enumerate(('direct', 'rigid'), 1):
            values = d['error_'+model][:, c]
            item = dict(camera=name, c=c, mode=mode, checked=int(np.isfinite(values).sum()), frame=None)
            if item['checked']:
                i, k = np.unravel_index(np.nanargmax(values), values.shape)
                frame = int(FRAMES[i])
                frames.add(frame)
                item.update(frame=frame, k=int(k), label=str(w['ids'][k]), error=float(values[i, k]))
            peaks.append(item)
    bad = FRAMES[~w['solved']]
    missing = int(bad[0]) if len(bad) else None
    if missing is not None:
        frames.add(missing)
    return dict(frames=sorted(frames), fixed=FIXED, peaks=peaks, first_missing=missing,
                total=len(FRAMES), solved=int(w['solved'].sum()), cameras=cameras)


def _gray(src, camera, frame):
    file = (src/camera/f'frame_{frame:06d}.bmp').resolve(strict=True)
    if not file.is_relative_to(src) or file.stat().st_size != WIDTH*HEIGHT+1078:
        raise ValueError('原图路径或尺寸不符')
    image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (HEIGHT, WIDTH) or image.dtype != np.uint8:
        raise ValueError('原片不是指定尺寸的八位灰度图')
    return image


def _encode(image, kind, options):
    ok, data = cv2.imencode('.'+kind, image, options)
    if not ok:
        raise RuntimeError('图像压缩失败')
    return 'data:image/'+kind+';base64,'+b64encode(data).decode('ascii')


def _pictures(gray, centers):
    # 预览覆盖完整画幅。局部按原像素整数边界剪裁，仅拼接、无缩放，用 PNG 无损保存。
    preview = cv2.resize(gray, (WIDTH//4, HEIGHT//4), interpolation=cv2.INTER_AREA)
    data = dict(preview=_encode(preview, 'jpeg', [cv2.IMWRITE_JPEG_QUALITY, 85]), tiles=[], atlas=None)
    if centers:
        cols = int(np.ceil(np.sqrt(len(centers))))
        rows = (len(centers)+cols-1)//cols
        atlas = np.zeros((rows*TILE, cols*TILE), np.uint8)
        for j, (x, y) in enumerate(centers):
            x0 = min(max(0, round(x)-TILE//2), WIDTH-TILE)
            y0 = min(max(0, round(y)-TILE//2), HEIGHT-TILE)
            u, v = j % cols*TILE, j//cols*TILE
            atlas[v:v+TILE, u:u+TILE] = gray[y0:y0+TILE, x0:x0+TILE]
            data['tiles'].append([u, v, x0, y0])
        data['atlas'] = _encode(atlas, 'png', [cv2.IMWRITE_PNG_COMPRESSION, 2])
    return data


def _coords(xy):
    return [[round(float(x), 6), round(float(y), 6)] if np.isfinite(x) and np.isfinite(y) else None
            for x, y in xy]


def _view(w, d, i, c, image, projection):
    groups = ((w['associations'][i, c], w['obs'][i, c]), (d['ids'][i, c], d['observed'][i, c]))
    assigned = [{int(r): j for j, r in enumerate(a) if r >= 0} for a, _ in groups]
    centers, tile, records = [], {}, []
    for source, (raw, obs) in enumerate(groups):
        points = []
        for j in np.flatnonzero(raw >= 0):
            r = int(raw[j])
            other = assigned[1-source].get(r, -1)
            conflict = other >= 0 and other != j
            if source and (other != d['assigned_elsewhere'][i, c, j] or conflict != d['conflict'][i, c, j]):
                raise ValueError('单机与全机的原峰身份交叉记录不符')
            xy = tuple(map(float, obs[j]))
            if r not in tile:
                tile[r] = len(centers)
                centers.append(xy)
            if centers[tile[r]] != xy:
                raise ValueError('同一原峰具有不同实测像素')
            full_id = other if source else j
            points.append(dict(k=int(j), raw=r, xy=xy, tile=tile[r], other=int(other),
                               ambiguous=bool(full_id >= 0 and w['ambiguous'][i, c, full_id]),
                               support=int(d['n_other_views'][i, c, j]) if source else None))
        records.append(points)
    return dict(points=records, predictions=[_coords(p) for p in
                (projection, d['projected_direct'][i, c], d['projected_rigid'][i, c])],
                **_pictures(image, centers))


def gallery(root, dest):
    """写一个无资源依赖的 HTML 和一份可追溯的抽样清单，不改封存目录。"""
    started = perf_counter()
    root, dest = Path(root).resolve(strict=True), Path(dest).resolve()
    seal, cameras, src = _sealed(root)
    if (not dest.is_relative_to(WORK.resolve()) or dest.is_relative_to(root)
            or dest.is_relative_to(src) or dest.exists()):
        raise ValueError('请在本轮工作区内另选未使用的独立输出目录')
    w, d = _read(root, cameras)
    sample = _sample(w, d, cameras)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    rows, tile_count = [], 0
    for frame in sample['frames']:
        i = int(np.searchsorted(FRAMES, frame))
        if w['solved'][i]:
            xy, depth = project(transform(w['pose'][i], w['body']), w['T'], w['P'])
            xy[depth <= 0] = np.nan
        else:
            xy = np.full((len(w['ids']), len(cameras), 2), np.nan)
        views = [_view(w, d, i, c, _gray(src, name, frame), xy[:, c]) for c, name in enumerate(cameras)]
        tile_count += sum(len(v['tiles']) for v in views)
        rows.append(dict(frame=frame, solved=bool(w['solved'][i]), held=bool(w['holdout'][i]), views=views))
    records = dict(sample, rows=rows, size=[WIDTH, HEIGHT], tile=TILE, ids=w['ids'].tolist())
    data = json.dumps(records, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    script = Path(__file__).with_suffix('.js').read_text(encoding='utf-8')
    if template.count('__RECORDS__') != 1 or template.count('__PROGRAM__') != 1:
        raise ValueError('画册模板缺少唯一的数据或程序位置')
    dest.mkdir(parents=True, exist_ok=False)
    page = dest/'原片核对.html'
    with page.open('x', encoding='utf-8') as fp:
        fp.write(template.replace('__PROGRAM__', script).replace('__RECORDS__', data))
    report(dest/'核对清单.json', dict(sample, source=root, version=seal['version'], sealed=seal['sealed'],
           images=len(cameras)*len(rows), tile_count=tile_count, tile=TILE, html_bytes=page.stat().st_size,
           method='1 为独立留机交会，2 为独立留机刚体预测。各取每机误差最大时刻，并列取首帧首身份。'
                  '完整视场预览缩小四倍，实测点附原始灰度无损裁片。仅展示抽样，全量结果未修改。',
           exported=stamp(), elapsed_s=perf_counter()-started))
    return page


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='本轮已封存的黑点根目录')
    parser.add_argument('dest', type=Path, help='与封存目录分离的全新输出目录')
    options = parser.parse_args()
    print(gallery(options.root, options.dest))
