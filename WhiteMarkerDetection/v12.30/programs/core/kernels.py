"""本轮编译、加载并检查原图测量内核。仅支持 Linux、AVX2 和已固定的求解器版本。"""
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import cv2
import numpy as np
import scipy

SCIPY_VERSION = '1.18.1'
if scipy.__version__ != SCIPY_VERSION:
    raise RuntimeError(f'二维解析信赖域入口要求 SciPy {SCIPY_VERSION}，当前版本 {scipy.__version__}')

_lib = None


def environment():
    compiler = shutil.which('g++')
    if compiler is None:
        raise FileNotFoundError('缺少支持 C++17 与 AVX2 的 g++')
    # 逐一核对本任务允许运行的处理器。未列出或缺少 AVX2 的处理器均不得接任务。
    assigned = os.sched_getaffinity(0)
    available = set()
    for block in Path('/proc/cpuinfo').read_text(encoding='ascii').split('\n\n'):
        cpu = {}
        for line in block.splitlines():
            key, sep, value = line.partition(':')
            if sep:
                cpu[key.strip()] = value.strip()
        if 'processor' in cpu and 'avx2' in cpu.get('flags', '').split():
            available.add(int(cpu['processor']))
    unavailable = sorted(assigned - available)
    if not assigned or unavailable:
        raise RuntimeError(f'部分已分配处理器不具备 AVX2 或无法核实，编号 {unavailable}')
    return dict(compiler=compiler, avx2=True, scipy=scipy.__version__)


def compile_reader(out):
    compiler = environment()['compiler']
    binary = out / 'libregions.so'
    if binary.is_symlink() or binary.exists():
        raise FileExistsError(binary)
    # 保留每一步 double 舍入，禁止浮点重排和乘加融合。
    subprocess.run([compiler, '-std=c++17', '-O3', '-mavx2', '-fno-fast-math', '-ffp-contract=off',
                    '-Wall', '-Wextra', '-Werror', '-fPIC', '-shared',
                    str(Path(__file__).with_name('extremal.cpp')), '-o', str(binary)], check=True)
    return binary


def start_engine(path):
    global _lib
    cv2.setNumThreads(1)
    lib = ct.CDLL(str(path.absolute()))
    P, I, D = ct.c_void_p, ct.c_int, ct.c_double
    for name, ret, args in [
        ('white_outer', I, [P, I, I, D, D, I, P, P, I]),
        ('ordered_peaks', I, [P, I, I, I, I, P, I]),
        ('fit_center', I, [P, I, I, P, I, P, P, P, D, D, D, I]),
        ('pixel_rhs', I, [I, I, I, P, P, P, P, P]),
        ('paired', I, [P, I, I, P, I, D, D, P, P]),
        ('haar_mad', D, [P, I, I, I]),
        ('ring_coords', I, [P, P, P, I, I, I, I, I, P, P]),
        ('ring_test', I, [P, P, I, I, I, P]),
        ('reduce4', I, [P, I, I, I, P]),
        ('moments4', I, [P, I, I, P, I, I, P])
    ]:
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = ret
    _lib = lib


def library():
    if _lib is None:
        raise RuntimeError('尚未加载本次编译的像素测量内核')
    return _lib


def check():
    result = environment()
    # 编译正式内核、解析全部符号并实际运行一组 AVX2 面积和，检查本机的舍入方式。
    with tempfile.TemporaryDirectory(prefix='reader_') as temp:
        start_engine(compile_reader(Path(temp)))
        image = np.arange(128, dtype=np.uint8).reshape(4, 32)
        image.reshape(4, 8, 4)[:, ::2, :] += 1
        out = np.empty((1, 8), np.uint8)
        if library().reduce4(image.ctypes.data, 32, 4, 32, out.ctypes.data) != 0:
            raise RuntimeError('编译成功但 AVX2 内核调用失败')
        ref = cv2.resize(image, (8, 1), interpolation=cv2.INTER_AREA)
        if not np.array_equal(out, ref):
            raise RuntimeError('原图面积缩放与本机 OpenCV 舍入方式不一致')
    return dict(result, compiler_test=True, avx2_test=True)
