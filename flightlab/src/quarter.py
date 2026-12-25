"""v8.4。对同规格的四路灰度 BMP 一次读取，按 4×4 像素块求均值，直接交给原热图网络。"""
from tracks import *
from recording import now
import ctypes,struct
from time import perf_counter
_PALETTE=np.arange(256,dtype=np.uint8)
_AREA=ctypes.CDLL(str(LAB/'work'/'native'/'area.so'))
_AREA.quarter.argtypes=(ctypes.c_void_p,ctypes.c_void_p)
_AREA.quarter.restype=None
def reduce_pixels(raw):
    if raw.shape!=(3000,4096) or raw.dtype!=np.uint8 or not raw.flags.c_contiguous:
        raise ValueError('需要 4096×3000 的连续灰度图')
    small=np.empty((750,1024),dtype=np.uint8)
    _AREA.quarter(raw.ctypes.data,small.ctypes.data)
    return small
def file_disk(path):
    at=now()
    s=perf_counter()
    data=np.fromfile(path,dtype=np.uint8)
    if len(data)!=1078+4096*3000 or struct.unpack_from('<2sI4xIIiiHHI',data)!=(b'BM',len(data),1078,40,4096,3000,1,8,0):
        raise ValueError(f'图像规格不符 {path}')
    if not (data[54:1078].reshape(256,4)[:,:3]==_PALETTE[:,None]).all():raise ValueError('非线性灰度表')
    tiny=reduce_pixels(data[1078:].reshape(3000,4096))
    return tiny,at,s,perf_counter()
