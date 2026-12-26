"""独立黑点试验的输入边界、时间分段和只追加的结果记录。"""
import csv
import json
import os
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'flightlab'
WORK = LAB / 'work' / 'black11'
DEFAULT_CAMERAS = ('BC-PC01-C0', 'BC-PC01-C1', 'BC-PC08-C0', 'BC-PC08-C1')


def camera_names(a):
    """顺序决定相机编号。名称必须与标定记录和每台相机的原图目录完全一致。"""
    if not isinstance(a, (list, tuple)) or len(a) < 2:
        raise ValueError('多机重建至少需要两台相机')
    for name in a:
        if (not isinstance(name, str) or not name.strip() or name in {'.', '..', 'combined'}
                or name.strip() != name or '/' in name or '\\' in name or not name.isprintable()):
            raise ValueError('相机名称不是有效的唯一目录名')
    if len(a) != len(set(a)):
        raise ValueError('相机列表含重复编号')
    return tuple(a)


CAMERAS = camera_names(json.loads(os.environ.get('FLIGHTLAB_CAMERAS_JSON', json.dumps(DEFAULT_CAMERAS))))
FRAMES = np.arange(135, 871, dtype=np.int32)
ZONE = timezone(timedelta(hours=8))


def stamp():
    return datetime.now(ZONE).strftime('%Y%m%d_%H%M%S_%f')


def holdout(frame):
    """16 组一段，整段分配，各机使用同一份划分。"""
    return ((np.asarray(frame, dtype=int) - 135) // 16) % 5 == 2


def blocks(frame):
    frame = np.asarray(frame, dtype=int)
    if frame.ndim != 1 or np.any(np.diff(frame) <= 0) or not np.isin(frame, FRAMES).all():
        raise ValueError('帧号必须有序、唯一并落在实验范围内')
    return np.split(frame, np.flatnonzero((np.diff(frame) != 1) | np.diff(holdout(frame))) + 1)


def clock(input_root=ROOT/'input'):
    input_root = Path(input_root).resolve(strict=True)
    ticks = []
    for cam in CAMERAS:
        with (input_root / cam / 'frames.csv').open(encoding='utf-8-sig') as stream:
            by_id = {}
            for r in csv.DictReader(stream):
                n = int(r['index'])
                if n in by_id or r['file'] != f'frame_{n:06d}.bmp':
                    raise ValueError('原图清单编号与文件名不一致')
                by_id[n] = int(r['timestamp'])
        ticks.append([by_id[f] for f in FRAMES])
    ticks = np.asarray(ticks, dtype=np.int64).T
    if np.any(np.diff(ticks, axis=0) <= 0):
        raise ValueError('时钟顺序错误')
    return ticks, (ticks - ticks[0]) / 1e9


def checked(file):
    path = Path(file).resolve(strict=True)
    if not path.is_relative_to(WORK.resolve(strict=True)) or not path.is_file():
        raise ValueError('只接受本轮独立工作区内的文件')
    return path


def load(file, fields=None):
    with np.load(checked(file), allow_pickle=False) as a:
        return {k: a[k] for k in (a.files if fields is None else fields)}


def calibrated(path):
    z = load(path, ('T', 'P'))
    T, P = z['T'].astype(float), z['P'].astype(float)
    if T.shape != (len(CAMERAS), 3, 4) or P.shape != (len(CAMERAS), 9):
        raise ValueError('相机数量和镜头参数必须与本次配置一致')
    if not np.isfinite(T).all() or not np.isfinite(P).all() or not (P[:, :2] > 0).all():
        raise ValueError('标定参数无效')
    R = T[:, :, :3]
    if np.max(np.abs(R @ R.transpose(0, 2, 1) - np.eye(3))) > 1e-6 or np.min(np.linalg.det(R)) < 0:
        raise ValueError('旋转矩阵有误')
    return T, P


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(y) for k, y in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(y) for y in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        return jsonable(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x.relative_to(ROOT) if x.is_relative_to(ROOT) else x)
    return x


def report(path, data):
    with path.open('x', encoding='utf8') as fp:
        json.dump(jsonable(data), fp, ensure_ascii=False, allow_nan=False, indent=2)


def archive(path, **data):
    if any(np.asarray(a).dtype.hasobject for a in data.values()):
        raise TypeError('不可序列化对象数组')
    with path.open('xb') as fp:
        np.savez_compressed(fp, **data)


class Record:
    def __init__(self, version, task, args):
        if any(c in version + task for c in '/\\') or not version.startswith('v'):
            raise ValueError('版本名或者任务名有误')
        self.begin = time.perf_counter()
        self.previous = self.begin
        self.path = WORK / 'main' / version / 'results' / (
            'frame_000135-frame_000870_' + version + '_' + task + '_' + stamp())
        if getattr(args, 'output', None) is not None:
            self.path = Path(args.output).resolve()
        if not self.path.is_relative_to(WORK.resolve()) or self.path == WORK.resolve():
            raise ValueError('输出只能写入独立试验目录内的新位置')
        self.path.mkdir(parents=True, exist_ok=False)
        report(self.path / 'configuration.json', dict(version=version, task=task,
               start=datetime.now(ZONE).isoformat(), pid=os.getpid(), args=vars(args)))
        print(self.path.relative_to(ROOT), flush=True)

    def event(self, phase, **items):
        now = time.perf_counter()
        record = dict(phase=phase, time=datetime.now(ZONE).isoformat(),
                      seconds=now - self.previous, elapsed=now - self.begin, **items)
        self.previous = now
        text = json.dumps(jsonable(record), ensure_ascii=False, allow_nan=False)
        with (self.path / 'events.jsonl').open('a', encoding='utf8') as out:
            out.write(text + '\n')
        print(text, flush=True)

    def done(self, **items):
        self.event('完成', **items)
        report(self.path / 'pipeline_complete.json', dict(
            completed=True, end=datetime.now(ZONE).isoformat(),
            wall_seconds=time.perf_counter() - self.begin, **items))
