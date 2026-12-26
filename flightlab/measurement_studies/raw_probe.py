"""仅用公开灰度图的计量探针。保留全部暗连通域，不赋物理编号、位姿或置信度。"""
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
import os
from pathlib import Path
import sys
import time

import cv2

cv2.setNumThreads(1)
clock = time.perf_counter_ns


def observe(row, root, calibration, t0):
    start = clock()
    img = cv2.imread(str(root/row["image"]), cv2.IMREAD_UNCHANGED)
    c = calibration[row["camera_id"]]
    if img is None or img.shape != (c["height"], c["width"]) or str(img.dtype)!="uint8":
        raise ValueError("灰度原图解码或尺寸失败")
    threshold, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, _, stats, centers = cv2.connectedComponentsWithStats(binary, connectivity=8)
    points = [dict(point_id=None, uv_px=centers[j].tolist(), area_px=int(stats[j, cv2.CC_STAT_AREA]))
              for j in range(1, n)]
    stop = clock()
    return dict(camera_id=row["camera_id"], frame_id=row["frame_id"], timestamp_ns=row["timestamp_ns"],
                points=points, threshold=threshold, start_ns=start-t0, stop_ns=stop-t0,
                elapsed_ns=stop-start)


def main():
    root = Path(sys.argv[1])
    if any(Path(s).exists() for s in ("/home/em", "/truth", "/input/../truth", "/input/truth")):
        raise RuntimeError("输入隔离失败")
    config = json.loads((root/"calibration.json").read_text())
    cameras = {c["camera_id"]:c for c in config["cameras"]}
    rows = [json.loads(s) for s in (root/"frames.jsonl").read_text().splitlines()]
    rows.sort(key=lambda r:(r["frame_id"],r["camera_id"]))
    t0 = clock()
    with ThreadPoolExecutor(max_workers=int(os.environ["WORKERS"])) as pool:
        for _, group in groupby(rows, key=lambda r:r["frame_id"]):
            start = clock()
            jobs = [pool.submit(observe, r, root, cameras, t0) for r in group if not r["dropped"]]
            results = [j.result() for j in jobs]
            batch_ns = clock()-start
            for row in results:
                row["batch_ns"] = batch_ns
                print(json.dumps(row, allow_nan=False, separators=(",",":")))
    print(json.dumps(dict(pid=os.getpid(), wall_ns=clock()-t0, images=sum(not r["dropped"] for r in rows),
                          cpu=sorted(os.sched_getaffinity(0)), isolation_checked=True)), file=sys.stderr)


if __name__ == "__main__":
    main()
