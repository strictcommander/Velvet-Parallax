"""独立测量入口。实际图像与时间清单必须一一对应，不按交集截短，也不按缺帧插补。"""
import csv
import re
import struct
from pathlib import Path
import numpy as np

def real_file(p):
    p = Path(p).absolute()
    if p.resolve(strict=True) != p or not p.is_file():
        raise ValueError(f'要求实体文件 {p}')
    return p

def image_path(root, camera, frame):
    return root / camera / f'frame_{frame:06d}.bmp'

def inventory(root, cameras, first=None, last=None):
    root = Path(root).absolute()
    if root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError('必须指定实体原图目录')
    names = tuple(cameras) if cameras else tuple(sorted(p.name for p in root.iterdir() if p.is_dir()))
    if len(names) < 3 or len(set(names)) != len(names):
        raise ValueError('独立现场标定需要至少三台不同的相机')
    if any(not k or Path(k).name != k or k in ('.','..') for k in names):
        raise ValueError('相机目录名非法')
    if (first is None) != (last is None):
        raise ValueError('请同时指定首帧和末帧，或同时省略')
    explicit = first is not None
    if explicit and not 0 <= first <= last <= 999999:
        raise ValueError('原图帧号范围错误')
    frame_ids = list(range(first,last+1)) if explicit else None
    times = []
    for cam in names:
        folder = root/cam
        if folder.resolve(strict=True)!=folder or not folder.is_dir():
            raise ValueError(f'机位必须是实体目录 {folder}')
        if not explicit:
            actual = []
            for p in folder.iterdir():
                if p.name == 'frames.csv':
                    continue
                found = re.fullmatch(r'frame_(\d{6})\.bmp',p.name)
                if not found:
                    raise ValueError(f'机位目录出现非标准图像文件 {p.name}')
                actual.append(int(found.group(1)))
            actual.sort()
            if not actual or actual != list(range(actual[0],actual[-1]+1)):
                raise ValueError(f'{cam} 的原图为空或不连续')
            if frame_ids is None:
                frame_ids = actual
            if actual!=frame_ids:
                raise ValueError('机位间原图清单不一致')
        stamp = {}
        with real_file(folder/'frames.csv').open(encoding='utf-8-sig',newline='') as src:
            for r in csv.DictReader(src):
                k = int(r['index'])
                if k in stamp or r['file']!=f'frame_{k:06d}.bmp':
                    raise ValueError(f'{cam} 的时间清单中有重复索引或非标准图名')
                stamp[k] = int(r['timestamp'])
        for k in frame_ids:
            real_file(image_path(root,cam,k))
            if k not in stamp:
                raise ValueError(f'{cam} 第{k}帧缺少原始时戳')
        line = [stamp[k] for k in frame_ids]
        if any(v<=u for u,v in zip(line,line[1:])):
            raise ValueError(f'{cam} 的采集时戳不严格递增')
        times.append(line)
    return root,names,np.asarray(frame_ids,np.int64),np.array(times,dtype=np.int64).T

def bitmap(path, size):
    width,height = size
    stride = (width+3)//4*4
    with real_file(path).open('rb') as h:
        raw = h.read(1078)
    spec = struct.unpack_from('<2sI4xIIiiHHI',raw)
    if spec!=(b'BM',1078+stride*height,1078,40,width,height,1,8,0) or path.stat().st_size!=spec[1]:
        raise ValueError(f'需要完整的未压缩 8 位灰度位图，分辨率由相机文件给出 {path}')
    if not (np.frombuffer(raw,np.uint8,offset=54).reshape(256,4)[:,:3]==np.arange(256)[:,None]).all():
        raise ValueError(f'调色板不是线性灰度 {path}')
    return np.memmap(path,mode='r',dtype=np.uint8,offset=1078,shape=(height,stride))[::-1,:width]
