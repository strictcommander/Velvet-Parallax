"""v11.1 全图黑点候选提速。与 detect_spots.seeds 共用高斯滤波与亚像素插值。"""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import cv2
import numpy as np
from detect_spots import ALPHA, OCTAVES, smooth, refine_maxima
from verify_fast_build import LIBRARY


@lru_cache(maxsize=1)
def _comparison():
    # 首次在新环境使用前执行 verify_fast_build.py。
    compare = ctypes.CDLL(str(LIBRARY)).enumerate_peaks
    ptr, size = ctypes.c_void_p, ctypes.c_ssize_t
    compare.argtypes = (ptr,ptr,ptr,ptr,size,size,ptr,size)
    compare.restype = size
    return compare


def maxima(current, previous, following, pitch, scale, threshold, dense_prev=None):
    if current.ndim!=2 or any(a.shape!=current.shape or a.dtype!=np.float32 or not a.flags.c_contiguous
                              for a in (current,previous,following)):
        raise ValueError('要求尺寸一致且行连续的单精度尺度平面')
    mask = current > threshold
    indices = np.empty(np.count_nonzero(mask),dtype=np.intp)
    n = _comparison()(current.ctypes.data,previous.ctypes.data,following.ctypes.data,
                      mask.ctypes.data,*mask.shape,indices.ctypes.data,len(indices))
    if not 0<=n<=len(indices):
        raise ArithmeticError('原生极值比较失败')
    y,x = np.divmod(indices[:n],current.shape[1])
    return refine_maxima(current,y,x,pitch,scale,dense_prev)


def detect(gray, noise, pool, dense=True):
    if gray.ndim!=2 or gray.dtype!=np.uint8 or not gray.size:
        raise ValueError('需要非空八位原始灰度平面')
    if not np.isfinite(noise) or noise<=0:
        raise ValueError('需要严格正的有限噪声尺度')
    inner = cv2.getGaussianKernel(7,np.sqrt(.5))
    outer = cv2.getGaussianKernel(11,np.sqrt(2.))
    norm = np.linalg.norm(outer@outer.T-np.pad(inner@inner.T,2))
    threshold = float(norm*noise*np.sqrt(2*np.log(2*OCTAVES*gray.size/ALPHA)))
    raw = np.ascontiguousarray(gray,dtype=np.float32)
    # 两个分支互不依赖，使用同一帧全幅卷积，边界条件及计算顺序保持不变。
    a = pool.submit(smooth,raw,.5)
    b = pool.submit(smooth,raw,1.)
    prev = smooth(raw,.25)
    low,mid = a.result(),b.result()
    del a,b,raw
    task = pool.submit(smooth,low,1.5)
    np.subtract(mid,prev,out=prev)
    high = task.result()
    del task
    peaks = []
    dense_prev = None
    for octave in range(OCTAVES):
        pitch = 2**octave
        a = pool.submit(smooth,mid,3.)
        b = pool.submit(smooth,high,6.)
        # 低、高频原数据消耗完毕后复用其空间。原始灰度和噪声估计始终只读。
        np.subtract(high,low,out=low)
        next_mid = a.result()
        np.subtract(next_mid,mid,out=mid)
        first = pool.submit(maxima,low,prev,mid,pitch,pitch,threshold,dense_prev)
        if octave+1<OCTAVES:
            next_low = high[::2,::2].copy()
        next_high = b.result()
        del a,b
        np.subtract(next_high,high,out=high)
        second = maxima(mid,low,high,pitch,np.sqrt(2.)*pitch,threshold)
        peaks.extend((first.result(),second))
        if octave+1<OCTAVES:
            # 下个八度首层峰需与降采样之前的完整窗口比较，保留奇数行列中的峰。
            dense_prev = cv2.dilate(mid,np.ones((5,5),np.uint8))[::2,::2].copy() if dense else None
            prev = mid[::2,::2].copy()
            low,mid,high = next_low,next_mid[::2,::2].copy(),next_high[::2,::2].copy()
        del next_mid,next_high
    s = np.vstack(peaks)
    return s[np.lexsort((s[:,0],s[:,1]))],threshold


def seeds(gray,noise,dense=True):
    with ThreadPoolExecutor(max_workers=2) as pool:
        return detect(gray,noise,pool,dense=dense)
