"""三标记仅从本次首张原图取得查询，按在线模型原有窗口顺序执行。"""
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from tracks import THREE
from queries import click, terminal_points
from reconstruction import Calibration, calibration, export, save
from board_measure import saddle, ring, speckle, template

def read(path):
    gray = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if gray is None or gray.shape != (1080, 1440) or gray.dtype != np.uint8:
        raise ValueError('需要 1440×1080 八位原始灰度图')
    return gray

def first_image(gray):
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, graph = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    rings = []
    if graph is None:
        raise ValueError('原图无圆环结构')
    for edge, node in zip(contours, graph[0]):
        if node[2] < 0 or len(edge) < 5:
            continue
        x, y, w, h = cv2.boundingRect(edge)
        if min(w, h) < 2 * 43 or max(w, h) > 2 * 65 + 1:
            continue
        center = np.array(cv2.fitEllipseDirect(edge)[0])
        if np.any(center < 69) or np.any(center >= np.array(gray.shape[::-1]) - 69):
            continue
        try:
            point, _ = ring(gray, center)
        except ArithmeticError:
            continue
        rings.append(point)
    if len(rings) != 1:
        raise ValueError(f'需要唯一完整圆环，实测 {len(rings)}')
    circle = rings[0]
    yy, xx = np.mgrid[-16:17, -16:17].astype(np.float32)
    r2 = xx * xx + yy * yy
    unit = r2.copy()
    unit[r2 == 0] = 1
    a = cv2.filter2D(gray, cv2.CV_32F, (xx * xx - yy * yy) / unit)
    b = cv2.filter2D(gray, cv2.CV_32F, 2 * xx * yy / unit)
    score = cv2.magnitude(a, b)
    score[:17] = score[-17:] = score[:, :17] = score[:, -17:] = 0
    _, _, _, best = cv2.minMaxLoc(score)
    corner = saddle(gray, np.array(best, dtype=float))
    dy, dx = np.gradient(gray.astype(np.float32))
    xx, yy, xy = (cv2.boxFilter(z, cv2.CV_32F, (81, 81)) for z in (dx * dx, dy * dy, dx * dy))
    precision = xx + yy - np.hypot(xx - yy, 2 * xy)
    y, x = np.ogrid[:gray.shape[0], :gray.shape[1]]
    legal = (x >= 51) & (x < gray.shape[1] - 51) & (y >= 51) & (y < gray.shape[0] - 51)
    for (u, v), half in ((circle, 68), (corner, 16)):
        legal &= np.maximum(abs(x - u), abs(y - v)) > half + 51
        legal &= np.maximum(abs(x - u), abs(y - v)) <= 511 - half - 51
    precision[~legal] = -np.inf
    if not np.isfinite(precision.max()) or precision.max() <= 0:
        raise ValueError('无可辨识散斑')
    xy = np.array(np.unravel_index(precision.argmax(), precision.shape))[::-1]
    return np.stack((corner, circle, xy))

def base_crop(points):
    radius = np.array([16, 68, 51])[:, None]
    low, high = ((points - radius).min(0), (points + radius).max(0))
    if np.any(low < 0) or np.any(high >= [1440, 1080]) or np.any(high - low > 511):
        raise ValueError('目标超出原模型测量窗口')
    origin = np.clip(np.rint((low + high - 511) / 2), 0, [1440 - 512, 1080 - 512]).astype(int)
    if np.any(origin > low) or np.any(origin + 511 < high):
        raise ValueError('裁切包含不完整模板')
    return origin

def track(model, files, query, offset):
    import torch
    q = torch.from_numpy(np.column_stack((np.zeros(3), query - offset)).astype('f'))[None].cuda()
    step = model.step
    n, buffer = (0, [])
    raw = np.full((len(files), 3, 2), np.nan)
    visible = np.zeros((len(files), 3), bool)
    u, v = offset
    with torch.inference_mode():
        while n < len(files):
            end = min(len(files), n + step if n else 2 * step)
            buffer = buffer[step:] + [read(f)[v:v + 512, u:u + 512].copy() for f in files[n:end]]
            x = torch.from_numpy(np.stack(buffer)).cuda()[None, :, None].expand(-1, -1, 3, -1, -1).float().contiguous()
            if n == 0:
                model(x, is_first_step=True, queries=q, add_support_grid=False)
            xy, ok = model(x, is_first_step=False, add_support_grid=False)
            if xy.shape != (1, end, 3, 2) or ok.shape != (1, end, 3):
                raise ValueError('首报输出长度不符')
            raw[n:end] = xy[0, n:].cpu().numpy() + offset
            visible[n:end] = ok[0, n:].cpu().numpy()
            n = end
    return (raw, visible, xy[0].cpu().numpy() + offset, ok[0].cpu().numpy())

def refine(files, raw, vis, query):
    xy = np.full_like(raw, np.nan)
    status = np.full(vis.shape, '模型未识别', object)
    x, y = np.rint(query[2]).astype(int)
    ref = template(read(files[0])[y - 41:y + 42, x - 41:x + 42])
    for i, file in enumerate(files):
        gray = read(file)
        for j in np.flatnonzero(vis[i]):
            pt = raw[i, j]
            if not np.all(np.isfinite(pt)):
                raise ValueError('可见点不是有限数')
            radius = [16, 68, 51][j]
            if np.any(np.rint(pt) < radius) or np.any(np.rint(pt) >= np.array([1440, 1080]) - radius):
                status[i, j] = '原图测量窗越界'
                continue
            try:
                if j == 0:
                    point = saddle(gray, pt)
                elif j == 1:
                    point, _ = ring(gray, pt)
                else:
                    point, _ = speckle(gray, pt, ref)
            except ArithmeticError as exc:
                status[i, j] = str(exc)
                continue
            xy[i, j] = point
            status[i, j] = '本次原图测量'
    return (xy, status)

def run(plan, job, out):
    from open_tracks import load
    root = Path(job['input'])
    cams = tuple(job['cameras']) or ('single',)
    many = len(cams) > 1
    if many and (not job['manual']):
        raise ValueError('多机散斑需在各相机本次首张原图点击相同物理位置')
    if many:
        calib = calibration(job['camera_source'], cams)
        if any((s != (1440, 1080) for s in calib.size)):
            raise ValueError('三标记原图与标定分辨率不符')
    else:
        calib = Calibration(cams, np.full((1, 3, 4), np.nan), np.full((1, 3, 3), np.nan), np.full((1, 5), np.nan), ((1440, 1080),))
    references, data = ({}, [])
    for cam in cams:
        files = sorted((root / cam if many else root).glob('Pic_*.bmp'))
        ids = [int(f.stem.split('-')[1]) for f in files]
        stamps = [f.stem[4:21] for f in files]
        time = [datetime.strptime(z, '%Y%m%d%H%M%S%f') for z in stamps]
        if not ids or np.any(np.diff(ids) != 1) or any((b <= a for a, b in zip(time, time[1:]))):
            raise ValueError('原始图序或时间戳不连续')
        if data and (ids != data[0][1] or stamps != data[0][2]):
            raise ValueError('多相机需逐幅同步时间戳')
        first = read(files[0])
        if job.get('manual_terminal'):
            # 原始目录只用于提示操作者。图像仍从本次隔离挂载中读取。
            source = Path(job['first_view_root']) / files[0].relative_to(root)
            query = terminal_points(first, THREE, source)
        elif job['manual']:
            query = click(first, THREE)
        else:
            query = first_image(first)
        offset = base_crop(query)
        references[cam] = dict(file=files[0].name, points=query.tolist(), offset=offset.tolist())
        data.append((files, ids, stamps, query, offset))
    mode = '本次首图终端选点' if job.get('manual_terminal') else '本次原图点击'
    if not job['manual']:
        mode = '自动首帧查询，散斑按平移信息量定义，无法据此验证历史散斑像素身份'
    save(out / 'queries.json', dict(source=mode, points=references))
    model = load('co')
    all_xy, all_states = ([], [])
    for cam, (files, ids, stamps, query, offset) in zip(cams, data):
        raw, vis, full, final = track(model, files, query, offset)
        with (out / f'{cam}_network.npz').open('xb') as fp:
            np.savez(fp, online=raw, online_visible=vis, xy=full, visible=final)
        xy, state = refine(files, raw, vis, query)
        all_xy.append(xy)
        all_states.append(state)
    return export(out, calib, data[0][1], np.column_stack([row[2] for row in data]), THREE, np.stack(all_xy, axis=1), np.stack(all_states, axis=1))
