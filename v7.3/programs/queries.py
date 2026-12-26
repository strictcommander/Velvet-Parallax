"""原图重新建立四个物理身份，不读取既有种子。"""
from tracks import *
from pipeline import image
import cv2
from reconstruction import export,save
from PIL import Image
from reconstruction import now
from time import perf_counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from operator import index
from pathlib import Path
from time import monotonic
import os
import traceback

def click(gray, ids):
    selected = []
    win = 'Click in order: ' + ', '.join(ids)
    view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1152, round(1152 * gray.shape[0] / gray.shape[1]))

    def record(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(selected) < len(ids):
            selected.append([x, y])
            cv2.drawMarker(view, (x, y), (0, 180, 255), cv2.MARKER_CROSS, 24, 3)
            cv2.imshow(win, view)
    cv2.setMouseCallback(win, record)
    try:
        cv2.imshow(win, view)
        while len(selected) < len(ids):
            if cv2.waitKey(50) == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                raise InterruptedError('本轮选点已取消')
    finally:
        cv2.destroyWindow(win)
    points = np.asarray(selected, dtype=float)
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError('查询点重复')
    return points

def reference(gray):
    from independent_query import detect_markers, identify_aircraft
    cv2.setRNGSeed(0)
    answer = identify_aircraft(detect_markers(gray), gray)
    if not answer['ok']:
        return None
    return np.asarray([answer['markers_by_identity'][label]['center_top'] for label in FOUR], float)

def _start(image, reference, cameras, frames, columns, cutoff):
    import cv2
    cv2.setNumThreads(1)
    global _task
    _task = image, reference, cameras, frames, columns, cutoff


def _scan(i, begin, end):
    image, reference, cameras, frames, columns, cutoff = _task
    rows = []
    for j in range(begin, end):
        if j >= cutoff[i]:
            break
        xy = error = None
        try:
            points = reference(image(cameras[i], frames[j]))
            if points is not None:
                xy = points[columns].tolist()
        except Exception:
            # 预读可能越过串行停止点。先保留原异常，若在有效前缀中则整次失败。
            error = traceback.format_exc()
        rows.append((j, xy, error))
        if xy is not None or error is not None:
            with cutoff.get_lock():
                cutoff[i] = min(cutoff[i], j)
            break
    return rows


def _schedule(pool, slots, span, cutoff, total, rows, on_error):
    # 为每台机保留自己的前缀边界。仅已实际检查且未命中的帧能推进边界。
    count = len(rows)
    front, issued = [0] * count, [0] * count
    pending = {}
    while True:
        while len(pending) < slots:
            with cutoff.get_lock():
                # 先填各机靠前的块，余下核自动转给未命中的机位。避免慢帧拖出无限预读。
                options = [(issued[i], i) for i in range(count)
                           if issued[i] < min(cutoff[i], front[i] + slots * span)]
                if not options:
                    break
                begin, i = min(options)
                end = min(begin + (span if begin else 1), total, front[i] + slots * span)
                pending[pool.submit(_scan, i, begin, end)] = (i, begin, end)
                issued[i] = end
        if not pending:
            return front
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            i, begin, end = pending.pop(future)
            for offset, (j, xy, error) in enumerate(future.result()):
                if j != begin + offset or j >= end or j in rows[i]:
                    raise RuntimeError('查询块返回顺序或唯一性错误')
                rows[i][j] = (xy, error)
            while rows[i].get(front[i]) == (None, None):
                front[i] += 1
            if front[i] in rows[i] and rows[i][front[i]][1] is not None:
                # 更早的帧已全部失败，原图或算法异常确实属于必需的前缀。
                with cutoff.get_lock():
                    cutoff[:] = [0] * count
                on_error(i, front[i], rows[i][front[i]][1])


def initialize_ordered(frames, ids, out, *, workers, cameras, image, reference,
                       labels, save, block=2):
    """仅在自动模式调用。传入本版顶层 image、reference 以及完整身份次序 labels。"""
    start = monotonic()
    out = Path(out)
    frames, ids, cameras = tuple(map(index, frames)), list(ids), tuple(cameras)
    labels = tuple(labels)
    workers, block = index(workers), index(block)
    if workers < 1 or block < 1:
        raise ValueError('并行数和分块长度须为正整数')
    if not frames or any(a >= b for a, b in zip(frames, frames[1:])):
        raise ValueError('查询帧须严格递增')
    if any(not values or len(set(values)) != len(values) for values in (ids, labels, cameras)):
        raise ValueError('机位及身份均须非空且不重复')
    columns = [labels.index(x) for x in ids]
    total = len(frames)
    slots = min(workers, len(os.sched_getaffinity(0)), total * len(cameras))
    ctx = get_context('spawn')
    cutoff = ctx.Array('q', [total] * len(cameras))
    rows = [{} for _ in cameras]

    def on_error(i, j, trace):
        save(out / 'query_failure.json', dict(camera=cameras[i], frame=frames[j],
             failed_frames=list(frames[:j]), traceback=trace))
        raise RuntimeError(f'{cameras[i]} 帧 {frames[j]}\n{trace}')

    with ProcessPoolExecutor(slots, mp_context=ctx, initializer=_start,
                             initargs=(image, reference, cameras, frames, columns, cutoff)) as pool:
        front = _schedule(pool, slots, block, cutoff, total, rows, on_error)
    result, prefix = {}, {}
    for i, camera in enumerate(cameras):
        j = front[i]
        if j != cutoff[i] or (j < total and j not in rows[i]):
            raise RuntimeError(f'{camera} 缺少必要的已测查询帧')
        record = dict(failed_frames=list(frames[:j]), hit=None,
                      read_count=len(rows[i]), extra=[])
        if j < total:
            xy, error = rows[i][j]
            if error is not None or xy is None:
                raise RuntimeError(f'{camera} 首个命中帧状态不一致')
            record['hit'] = frames[j]
            result[camera] = dict(frame=frames[j], xy=xy, labels=ids)
        for k in sorted(rows[i]):
            if k > j:
                xy, error = rows[i][k]
                record['extra'].append(dict(frame=frames[k], matched=xy is not None, error=error))
        prefix[camera] = record
    save(out / 'query_prefix.json', dict(cameras=cameras, frames=frames, labels=ids,
         workers=slots, block=block, seconds=monotonic() - start, prefix=prefix))
    missing = [c for c in cameras if c not in result]
    save(out / 'queries.json', dict(mode='当次原图独立四圆几何', first_unique=result, missing=missing))
    if not result:
        raise ValueError('原图无唯一可初始化查询点')
    return result


def initialize(frames, ids, manual, out, workers):
    if not manual:
        return initialize_ordered(frames, ids, out, workers=workers, cameras=AIR,
                                  image=image, reference=reference, labels=FOUR, save=save)
    result = {}
    for camera in AIR:
        frame = frames[0]
        points = click(image(camera, frame), ids)
        result[camera] = dict(frame=frame, xy=points.tolist(), labels=ids)
    save(out / 'queries.json', dict(mode='当次原图点击', first_unique=result, missing=[]))
    return result


def raw_rgb(cam, frame):
    with Image.open(BASE / 'input' / cam / f'frame_{frame:06d}.bmp') as im:
        if im.size != (4096, 3000) or im.mode != 'L':
            raise ValueError('飞机原图格式错误')
        gray = np.array(im.resize((512, 375), Image.Resampling.BOX))
    return np.repeat(np.pad(gray, ((68, 69), (0, 0)))[..., None], 3, axis=-1)

def clips(name, frames, ref, refine, out):
    import torch
    from open_tracks import load, predict
    from measure import fit
    model = load(name)
    shape = (len(frames), len(AIR), len(FOUR))
    raw = np.full((*shape, 2), np.nan)
    obs = np.full_like(raw, np.nan)
    status = np.full(shape, '相机无独立查询', object)
    shift = np.array([0, 68], dtype=np.float32)
    with torch.inference_mode():
        for c, cam in enumerate(AIR):
            if cam not in ref:
                continue
            seed = ref[cam]
            query = np.asarray(seed['xy'], dtype=np.float32)
            frame = seed['frame']
            initial = raw_rgb(cam, frame)
            xy = ((query + 0.5) / 8 - 0.5 + shift).astype(np.float32)
            for start in range(0, len(frames), 15):
                block = frames[start:start + 15]
                video = np.stack([initial, *(raw_rgb(cam, f) for f in block)])
                pos, visible = predict(name, model, video, xy)
                if pos.shape != (len(block) + 1, 4, 2) or visible.shape != (len(block) + 1, 4):
                    raise ValueError('跟踪器返回的帧或身份数不符')
                for k, f in enumerate(block, start=1):
                    i = frames.index(f)
                    points = (pos[k] + 0.5 - shift) * 8 - 0.5
                    raw[i, c] = points
                    gray = image(cam, f)
                    for m, pt in enumerate(points):
                        key = (i, c, m)
                        if not bool(visible[k, m]):
                            status[key] = '模型不可见'
                        elif not np.isfinite(pt).all():
                            raise ValueError('可见点坐标无效')
                        elif np.any(pt < 0) or np.any(pt >= (4096, 3000)):
                            status[key] = '模型预测在原图外'
                        else:
                            fitted = fit(gray, pt)
                            if fitted is None:
                                status[key] = '原图灰度定位未解'
                            else:
                                obs[key] = fitted[:2]
                                status[key] = '查询原图重测' if f == frame else '已识别'
    with (out / 'network.npz').open('xb') as fp:
        np.savez(fp, frames=list(frames), raw=raw)
    return (obs, status)

def replay(plan, job, out, frames, calib, stamps):
    ref = initialize(frames, plan.identities, job['manual'], out, job['workers'])
    if os.environ.get('BLACK_GPU_PHASED') == '1':
        # 原图预标定已完成，尚未进入网络加载。只接受本次输出目录内的新授权。
        import stat
        from time import sleep
        grant = out / 'gpu.granted'
        if os.path.lexists(grant):
            raise FileExistsError('显卡申请前已有授权文件')
        requested, start = now(), perf_counter()
        save(out / 'gpu.request', dict(version=plan.name, requested=requested))
        while True:
            try:
                token = grant.lstat()
            except FileNotFoundError:
                sleep(0.25)
                continue
            if not stat.S_ISREG(token.st_mode) or token.st_uid != os.geteuid() or token.st_nlink != 1:
                raise ValueError('显卡授权须为本次任务的独立普通文件')
            break
        save(out / 'gpu_wait.json', dict(version=plan.name, requested=requested,
             granted=now(), seconds=perf_counter() - start))
    methods = ('co', 'boots', 'next')
    reports = {}
    for name in methods:
        path = out / name
        path.mkdir()
        xy, state = clips(name, frames, ref, plan.name == 'v7.3', path)
        reports[name] = export(path, calib, list(frames), stamps, FOUR, xy, state)
    return reports
