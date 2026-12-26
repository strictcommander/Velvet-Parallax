"""按本次已识别点提取未重采样的原始图像窗口。"""
from tracks import files
import numpy as np
import struct
from scipy.optimize import least_squares
def window(cam, frame, x, y):
    """读取绝对 64 像素网格及周围八格，不翻写或重采样原图。"""
    w, h, cell = 4096, 3000, 64
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError('原图坐标越界')
    x0, y0 = int(x//cell)*cell, int(y//cell)*cell
    left, top = max(x0-cell, 0), max(y0-cell, 0)
    right, bottom = min(x0+2*cell, w), min(y0+2*cell, h)
    with files(cam, frame).open('rb') as fp:
        head = fp.read(1078)
        spec = struct.unpack_from('<2sI4xIIiiHHI', head)
        if spec != (b'BM', w*h+1078, 1078, 40, w, h, 1, 8, 0):
            raise ValueError('不是原始 8 位灰度 BMP')
        palette = np.frombuffer(head, dtype=np.uint8, offset=54).reshape(256, 4)
        if not np.array_equal(palette[:, :3], np.repeat(np.arange(256)[:, None], 3, axis=1)):
            raise ValueError('非线性调色板')
        fp.seek(1078+(h-bottom)*w)
        raw = np.frombuffer(fp.read((bottom-top)*w), dtype=np.uint8).reshape(bottom-top, w)
    return raw[::-1, left:right].copy(), np.array([left, top], dtype=float)
