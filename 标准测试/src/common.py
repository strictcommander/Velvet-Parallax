"""本次四机原片目录、记录和互不重叠的用途分组。"""

import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

cv.setNumThreads(1)
CAMERAS = ("BC-PC01-C0", "BC-PC01-C1", "BC-PC08-C0", "BC-PC08-C1")
POINTS = ("主翼右", "主翼左", "尾翼右", "尾翼左")
SIZE = (4096, 3000)


def partition(t):
    """按连续十帧一块预留，所有相机共用同一个分组。"""
    return ("optics", "optics", "optics", "scale", "blind")[(t // 10) % 5]


def read_image(path):
    gray = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_UNCHANGED)
    if gray is None or gray.shape != SIZE[::-1] or gray.dtype != np.uint8:
        raise ValueError(f"无有效的全分辨率单色图像 {path}")
    return gray


def image_path(root, c, t):
    return Path(root) / CAMERAS[c] / "bmp" / f"frame_{t:06d}.bmp"


def read_frame(root, c, t):
    return read_image(image_path(root, c, t))


def load_meta(root):
    meta, stamps = [], []
    for c, name in enumerate(CAMERAS):
        folder = Path(root) / name
        m = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
        if m["camera_id"] != name or m["sync"]["mode"] != "hardware":
            raise ValueError("相机或同步模式不符")
        with (folder / "bmp" / "frames.csv").open(encoding="utf-8-sig") as fp:
            rows = list(csv.DictReader(fp))
        if len(rows) != m["frames_saved"] or m["tick_hz"] != 1_000_000_000:
            raise ValueError("帧数或计时单位不符")
        for t, row in enumerate(rows):
            if int(row["index"]) != t or row["file"] != image_path(root, c, t).name:
                raise ValueError(f"原始清单断号或图像命名不符 {name} {t}")
        ts = np.array([int(r["timestamp"]) for r in rows], dtype=np.int64)
        if np.any(np.diff(ts) <= 0):
            raise ValueError("原始时钟不递增")
        meta.append(m)
        stamps.append(ts)
    if len({m["run_id"] for m in meta}) != 1:
        raise ValueError("混入不同行次")
    return meta, np.stack(stamps)


def write_csv(path, header, rows):
    with Path(path).open("x", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        for row in rows:
            if len(row) != len(header):
                raise ValueError((header, row))
            writer.writerow(["" if isinstance(x, (float, np.floating)) and not np.isfinite(x) else x
                             for x in row])


def write_json(path, result):
    with Path(path).open("x", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2, allow_nan=False)
        fp.write("\n")
