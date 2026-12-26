"""从本次原图获取查询点，按每个跟踪器自己的推理接口输出。"""
from pathlib import Path
import os
import math
import sys
import cv2
import numpy as np
from PIL import Image
from catalogue import AIR, BASE, FOUR, RIGHT
from pipeline import image
from reconstruction import export, save


def click(gray, ids):
    # 人工路径只接受当前原图窗口的点击事件，不接受旧坐标文件。
    selected = []
    win = 'Click in order: ' + ', '.join(ids)
    view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1152, round(1152*gray.shape[0]/gray.shape[1]))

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
    save(out/'queries.json', dict(mode='当次原图点击' if manual else '当次原图独立四圆几何',
                                  first_unique=result, missing=[c for c in AIR if c not in result]))
    if not result:
        raise ValueError('原图无唯一可初始化查询点')
    return result


def mose(frames, ref, out):
    import torch
    from torch.nn.functional import grid_sample
    sys.path.insert(0, str(BASE/'MoSE3'/'repo'))
    from mose3.models.mose3 import MoSE3
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = MoSE3.from_pretrained(str(BASE/'MoSE3'/'weights'), strict=True).eval().cuda()
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError('v1 原生要求全精度')
    w, h = 1008, 336
    # 以本次查询确定等比裁切，只保留原版网络分辨率及六帧窗口，不复制历史锚点或裁切。
    boxes = {}
    for camera in AIR:
        if camera in ref:
            x, y = ref[camera]['xy'][0]
            left = int(np.clip(round(x-1650), 0, 4096-3300))
            top = int(np.clip(round(y-550), 0, 3000-1100))
            boxes[camera] = [left, top, left+3300, top+1100]
    save(out/'query_crops.json', boxes)

    def source(cam, f):
        with Image.open(Path(os.environ['HISTORICAL_INPUT'])/cam/f'frame_{f:06d}.bmp') as im:
            if im.size != (4096, 3000) or im.mode != 'L':
                raise ValueError('原图格式错误')
            a = np.array(im.crop(boxes[cam]).resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
        return torch.from_numpy(a/255.).unsqueeze(0).expand(3, -1, -1).contiguous()

    xy = np.full((len(frames), len(AIR), 1, 2), np.nan)
    scores = np.full(xy.shape[:-1], np.nan)
    status = np.full(scores.shape, '相机无独立查询', object)
    with torch.inference_mode():
        for c, cam in enumerate(AIR):
            if cam not in ref:
                continue
            anchor = ref[cam]['frame']
            left, top, right, bottom = boxes[cam]
            extent = np.array([right-left, bottom-top])
            scale = np.array([w, h])/extent
            q = (np.array(ref[cam]['xy'][0]) - [left, top] + .5)*scale-.5
            grid = torch.tensor(2*q/([w-1, h-1])-1, device='cuda', dtype=torch.float32).reshape(1, 1, 1, 2)
            for k in range(0, len(frames), 6):
                block = frames[k:k+6]
                pack = list(dict.fromkeys([anchor, *frames[max(0, k-1):k], *block]))
                data = torch.stack([source(cam, f) for f in pack])[None].cuda()
                result = model(data, query_frame_idx=0)
                gx = grid.expand(len(pack), -1, -1, -1)
                raw = result['tracks_pix_norm'][0].permute(0, 3, 1, 2)
                uv = grid_sample(raw, gx, align_corners=True)[:, :, 0, 0].cpu().numpy()
                vis = grid_sample(result['visibility_logits'][0].unsqueeze(1), gx,
                                  align_corners=True)[:, 0, 0, 0].cpu().numpy()
                uv = uv*(.5*math.hypot(w, h)) + [(w-1)/2, (h-1)/2]
                if not np.all(np.isfinite(uv)) or not np.all(np.isfinite(vis)):
                    raise ValueError('模型返回非有限数据')
                for f in block:
                    i, j = frames.index(f), pack.index(f)
                    xy[i, c, 0] = (uv[j]+.5)/scale-.5+[left, top]
                    scores[i, c, 0] = vis[j]
                    status[i, c, 0] = '原始预测，非身份验证' if f != anchor else '查询帧原始预测'
    with (out/'network.npz').open('xb') as fp:
        np.savez(fp, frames=list(frames), raw=xy, logits=scores)
    # v1 原生只产生预测。单独保存全部原始值，三维观测须由可见且在图内的预测组成。
    keep = (scores > 0) & (xy >= 0).all(-1) & (xy < [4096, 3000]).all(-1)
    status[~keep & np.isfinite(scores)] = '不可见或图外，原始预测保留'
    return np.where(keep[..., None], xy, np.nan), status


def replay(plan, job, out, frames, calib, stamps):
    ref = initialize(frames, plan.identities, job['manual'], out, job['workers'])
    if plan.name != 'v1' or tuple(plan.identities) != RIGHT:
        raise ValueError('此模块仅供单点固定参考模型')
    xy, state = mose(frames, ref, out)
    return export(out, calib, list(frames), stamps, RIGHT, xy, state)
