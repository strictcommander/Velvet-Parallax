"""从多机原图和独立相机标定建立本次运行自己的观测，不搜索其他版本目录。"""
from pathlib import Path
from zipfile import ZipFile
import resource
import subprocess
import sys
import time
import json
import os
from black_data import CAMERAS, FRAMES, ROOT, holdout, clock, report
from calib_scene import external


HERE = Path(__file__).resolve().parent
MEMBER = 'parameters/cameras_raw4096.json'


def copy_calibration(source, dst):
    """只读一份原标定，不接收从飞行跟踪或旧姿态导出的相机矩阵。"""
    source = Path(source).resolve(strict=True)
    if source.suffix.lower() == '.zip':
        with ZipFile(source) as package:
            members = [m for m in package.infolist() if
                       m.filename == MEMBER or m.filename.endswith('/'+MEMBER)]
            if len(members) != 1 or members[0].file_size > 1048576:
                raise ValueError('原始标定包未包含唯一的完整相机记录')
            raw = package.read(members[0])
            name = members[0].filename
    elif source.name == 'cameras_raw4096.json':
        raw = source.read_bytes()
        name = source.name
    else:
        raise ValueError('需要独立标定包或包内的原始四千像素相机文件')
    target = dst/'cameras_raw4096.json'
    with target.open('xb') as fb:
        fb.write(raw)
    external(target)
    report(dst/'source.json', dict(original=source, member=name, bytes=len(raw)))
    return target


def acquisition(root, folder):
    root = Path(root).resolve(strict=True)
    ticks, relative = clock(root)
    files = []
    for f in FRAMES:
        for c, cam in enumerate(CAMERAS):
            path = root/cam/f'frame_{int(f):06d}.bmp'
            if not path.is_file() or not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f'缺图或路径越界 {path.name}')
            files.append(path.stat().st_size)
    if len(files) != len(CAMERAS)*len(FRAMES) or set(files) != {4096*3000+1078}:
        raise ValueError('要求每个时刻提供多机未经重采样的完整原图')
    timing = dict(input=root, images=len(files), bytes=sum(files), frame=FRAMES,
                  camera=CAMERAS, clock=ticks, relative_s_1GHz=relative,
                  development=FRAMES[~holdout(FRAMES)], holdout=FRAMES[holdout(FRAMES)],
                  note='保留机器原始时钟，相对秒按十亿赫兹换算。仅靠时钟序列不能证明曝光同步。')
    report(folder/'input.json', timing)
    return timing


def usage():
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    io = {}
    with Path('/proc/self/io').open() as f:
        for line in f:
            name, n = line.split(':')
            if name in ('read_bytes', 'write_bytes', 'rchar', 'wchar'):
                io[name] = int(n)
    return dict(child_cpu_s=used.ru_utime+used.ru_stime, **io)


def execute(log, stage, script, args, output):
    """子程序继承本次受控计算队列所在进程组，不再开第二把锁。"""
    command = [sys.executable, '-B', '-u', str(HERE/script)] + [str(a) for a in args]
    if output.exists():
        raise FileExistsError(output)
    log.event(stage+'开始', command=command[3:])
    before = usage()
    started = time.perf_counter()
    with (log.path/(output.name+'.log')).open('xb') as fp:
        try:
            subprocess.run(command, cwd=ROOT, stdout=fp, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as e:
            log.event(stage+'失败', exit_code=e.returncode, log=fp.name)
            raise
    elapsed = time.perf_counter()-started
    after = usage()
    done = json.loads((output/'pipeline_complete.json').read_text(encoding='utf8'))
    if not (done.get('completed') is True or done.get('stage') == 'complete'):
        raise RuntimeError('阶段没有完整收尾记录 '+stage)
    log.event(stage+'完成', wall_s=elapsed, usage={k:after[k]-v for k, v in before.items()})


def initialize(args, log):
    folder = log.path
    root = Path(args.input).resolve(strict=True)
    if (args.reference_camera is None) == (args.landmarks is None):
        raise ValueError('需要指定独立场地基准或已经核实未移动的参考机位')
    if args.landmarks is not None and args.regions is None:
        raise ValueError('独立场地模式需指定全部机位的固定区域')
    if args.reference_camera is not None and args.regions is not None:
        raise ValueError('参考相机模式不接受场地固定区域')
    timing = acquisition(root, folder)
    supplied = folder/'source'
    supplied.mkdir()
    source = copy_calibration(args.camera_source, supplied)
    log.event('核对输入', images=timing['images'], bytes=timing['bytes'],
              workers=args.workers, pid=os.getpid())
    scene, cameras = [folder/k for k in ('scene', 'cameras')]
    os.environ['FLIGHTLAB_NATIVE_DIR'] = str(folder/'native')
    from verify_fast_build import build
    build()
    log.event('构建原生比较库')
    execute(log, '两组独立场景', 'calib_scene.py',
            ['--input', root, '--output', scene], scene)
    destination = folder/'anchor'
    if args.landmarks is not None:
        execute(log, '相机外部标定核对', 'calib_match.py',
                [scene, '--camera-source', source, '--regions', Path(args.regions).resolve(strict=True),
                 '--output', cameras], cameras)
        execute(log, '场地基准重建', 'calib_anchor.py',
                [scene, '--camera-source', source, '--landmarks', Path(args.landmarks).resolve(strict=True),
                 '--output', destination], destination)
    else:
        execute(log, '指定参考相机', 'calib_reference.py',
                ['--camera-source', source, '--reference-camera', args.reference_camera,
                 '--output', destination], destination)
    return destination, scene
