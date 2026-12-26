"""原图重新建立四个物理身份，不读取既有种子。"""
from tracks import *
from pipeline import image
import cv2
from reconstruction import export,save
from PIL import Image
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

def first_observation(task):
    """在一个机位内严格按时间寻找首个可唯一识别的原始观测。"""
    camera, frames, ids, manual = task
    cv2.setNumThreads(1)
    for frame in frames:
        gray = image(camera, frame)
        if manual:
            points = click(gray, ids)
        else:
            complete = reference(gray)
            if complete is None:
                continue
            points = complete[[FOUR.index(x) for x in ids]]
        return camera, dict(frame=frame, xy=points.tolist(), labels=ids)
    return camera, None


def initialize(frames, ids, manual, out, workers):
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    tasks = [(camera, frames, ids, manual) for camera in AIR]
    count = min(workers, len(tasks), len(os.sched_getaffinity(0)))
    if manual or count == 1:
        found = list(map(first_observation, tasks))
    else:
        # 每个机位只由一个进程扫描。按原机位顺序收回，不按任务结束先后选点。
        with ProcessPoolExecutor(count, mp_context=get_context('spawn')) as pool:
            found = list(pool.map(first_observation, tasks))
    result = {camera: item for camera, item in found if item is not None}
    save(out / 'queries.json', dict(mode='当次原图点击' if manual else '当次原图独立四圆几何', first_unique=result, missing=[c for c in AIR if c not in result]))
    if not result:
        raise ValueError('原图无唯一可初始化查询点')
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
                    gray = None
                    for m, pt in enumerate(points):
                        key = (i, c, m)
                        if not bool(visible[k, m]):
                            status[key] = '模型不可见'
                        elif not np.isfinite(pt).all():
                            raise ValueError('可见点坐标无效')
                        elif np.any(pt < 0) or np.any(pt >= (4096, 3000)):
                            status[key] = '模型预测在原图外'
                        else:
                            fitted = pt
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
    methods = ('boots',)
    reports = {}
    for name in methods:
        path = out / name
        path.mkdir()
        xy, state = clips(name, frames, ref, plan.name == 'v7.3', path)
        reports[name] = export(path, calib, list(frames), stamps, FOUR, xy, state)
    return reports
