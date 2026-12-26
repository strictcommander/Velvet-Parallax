"""核对原图文件名、四机时钟和像素尺寸。"""
from tracks import *
import cv2
def clock(root, frames):
    times = np.empty((len(frames), len(AIR)), np.int64)
    for j, cam in enumerate(AIR):
        records = {}
        with (root/cam/'frames.csv').open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                i = int(row['index'])
                if i not in frames:
                    continue
                if row['file'] != f'frame_{i:06d}.bmp' or i in records:
                    raise ValueError('帧清单不一致')
                records[i] = int(row['timestamp'])
        if list(records) != list(frames):
            raise ValueError('时间戳缺失或顺序错误')
        times[:, j] = list(records.values())
    if len(times) > 1:
        diff = np.diff(times, axis=0)
        if np.min(diff) <= 0 or np.any(np.ptp(times - times[0], axis=1) * 2 >= np.min(diff)):
            raise ValueError('四路采集时间存在错帧风险')
    return times

def image(cam, frame):
    path = BASE/'input'/cam/f'frame_{frame:06d}.bmp'
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.shape != (3000, 4096) or raw.dtype != np.uint8:
        raise ValueError('需要原始 4096×3000 灰度图 ' + str(path))
    return raw
