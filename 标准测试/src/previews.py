"""可移植的四机缩略图。等比例区域平均，保持原始灰度，标记在查看器独立绘制。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from common import load_meta, read_frame


def render(job):
    root, out, t = job
    images = []
    for c in range(4):
        image = read_frame(root, c, t)
        images.append(cv.resize(image, (768, 563), interpolation=cv.INTER_AREA))
    board = np.vstack((np.hstack(images[:2]), np.hstack(images[2:])))
    ok, content = cv.imencode(".jpg", board, [cv.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("缩略图编码失败")
    with (out/f"{t:06d}.jpg").open("xb") as f:
        f.write(content.tobytes())
    return len(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    a = parser.parse_args()
    _, ts = load_meta(a.root)
    a.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        jobs = [(a.root, a.out, t) for t in range(ts.shape[1])]
        sizes = list(pool.map(render, jobs, chunksize=3))
        print(len(sizes), sum(sizes))
