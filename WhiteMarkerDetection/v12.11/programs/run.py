"""把这次的原片、独立标定和本版源码挂到隔离目录，只对新建的本次输出开放写入。"""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time


PACKAGE = Path(__file__).resolve().parents[1]
ZONE = timezone(timedelta(hours=8))
VERSION = 'v12.11'


def now():
    return datetime.now(ZONE)


def exact(p, root, *, measurement=False):
    path = Path(p).absolute()
    if path.resolve(strict=True) != path or path == root or not path.is_relative_to(root):
        raise ValueError(f'要求工作区内的独立实体路径 {path}')
    if measurement and {'results','work','tmp','predictions','artifacts'}.intersection(path.relative_to(root).parts):
        raise ValueError('原始输入不能来自历史任务、临时目录或旧版结果')
    return path


def save(path, value):
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument('--workspace', type=Path, default=PACKAGE.parents[1])
    cli.add_argument('--venv', type=Path, default=Path(sys.prefix))
    cli.add_argument('--software', type=Path, help='SciPy 独立安装目录')
    cli.add_argument('--input-root', type=Path)
    cli.add_argument('--calibration-root', type=Path)
    cli.add_argument('--output-root', type=Path, default=PACKAGE/'results')
    cli.add_argument('--workers', type=int, default=len(os.sched_getaffinity(0)))
    cli.add_argument('--cameras', nargs='+')
    cli.add_argument('--first', type=int)
    cli.add_argument('--last', type=int)
    split = cli.add_mutually_exclusive_group()
    split.add_argument('--fold', type=int, choices=range(5), default=2)
    split.add_argument('--crossfit-five', action='store_true', help='分段轮换五次，逐折独立标定和交会')
    cli.add_argument('--check', action='store_true', help='核对帧清单、时钟与标定资料，不做提点和建图')
    a = cli.parse_args()
    root = a.workspace.resolve(strict=True)
    if root == Path('/') or root == PACKAGE or not PACKAGE.is_relative_to(root):
        raise ValueError('源码必须在项目工作区内部')
    if not 1 <= a.workers <= len(os.sched_getaffinity(0)):
        raise ValueError('进程数超出本轮分配的逻辑核数')
    if (a.first is None) != (a.last is None):
        raise ValueError('必须同时指定首末帧或同时省略')
    raw = exact(a.input_root or root/'input', root, measurement=True)
    survey = exact(a.calibration_root or root/'Calibration'/'independent', root, measurement=True)
    core = exact(PACKAGE/'programs'/'core', root)
    spec = json.loads(exact(PACKAGE/'configs'/'version.json', root).read_text(encoding='utf8'))
    files = sorted(p.name for p in core.iterdir() if p.is_file() and not p.is_symlink())
    if spec['name'] != VERSION or sorted(spec['files']) != files or len(files) != len(list(core.iterdir())):
        raise ValueError('本版代码与清单不一致')
    venv = exact(a.venv, root)
    if not (venv/'pyvenv.cfg').is_file() or not (venv/'bin'/'python').is_file():
        raise ValueError('需要独立 Python 环境')
    if a.output_root == PACKAGE/'results' and not a.output_root.exists():
        a.output_root.mkdir(mode=0o700)
    output = exact(a.output_root, root)
    if (not output.is_dir() or output == PACKAGE or any(output.is_relative_to(p) or p.is_relative_to(output)
            for p in (core, venv, raw, survey)) or raw.is_relative_to(survey) or survey.is_relative_to(raw)):
        raise ValueError('原图、标定、程序和结果必须存放在独立目录')
    # 隐藏整个工作区。本版不向子进程提供模型权重、其他版本或图形设备。
    code = PACKAGE/'programs'/'core'
    target = PACKAGE/'current'
    scratch = target/'temp'
    product = target/'data'
    command = ['bwrap','--die-with-parent','--ro-bind','/','/','--tmpfs',str(root),
               '--proc','/proc','--dev','/dev','--chdir',str(code)]
    mounts = []
    def attach(p, dest, writable=False):
        actual = exact(p, root)
        if not dest.is_relative_to(PACKAGE) or '..' in dest.parts:
            raise ValueError('挂载目标越界')
        if writable and (dest not in (product,scratch) or actual.parent != folder):
            raise ValueError('仅本轮独立结果和临时目录可写')
        command.extend(['--bind' if writable else '--ro-bind',str(actual),str(dest)])
        mounts.append(dict(path=str(actual),target=str(dest),write=writable))

    attach(core, code)
    attach(venv, PACKAGE/'env')
    search = [str(code)]
    if a.software:
        software = exact(a.software, root)
        info, = software.glob('scipy-*.dist-info')
        for part in ['scipy','scipy.libs',info.name]:
            attach(software/part,PACKAGE/'software'/part)
        search.append(str(PACKAGE/'software'))
    attach(raw, PACKAGE/'input')
    for name in ['cameras_raw4096.json','station_landmarks.json']:
        attach(survey/name,PACKAGE/'survey'/name)
    started = now()
    label = '环境核对' if a.check else ('五折复验' if a.crossfit_five else '独立原图')
    folder = output/(VERSION+'_'+label+'_'+started.strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(mode=0o700)
    for p in [scratch,product]:
        real = folder/p.name
        real.mkdir(mode=0o700)
        attach(real,p,True)
    env = dict(PATH='/usr/bin:/bin', TMPDIR=str(scratch), HOME=str(scratch),
               XDG_CACHE_HOME=str(scratch), TZ='Asia/Shanghai', LANG='C.UTF-8',
               PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONPATH=os.pathsep.join(search),
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', OPENCV_OPENCL_RUNTIME='disabled')
    command += [str(PACKAGE/'env'/'bin'/'python'),'-Bu',str(code/'measure.py'),
                '--input',str(PACKAGE/'input'),'--camera-source',str(PACKAGE/'survey'/'cameras_raw4096.json'),
                '--landmarks',str(PACKAGE/'survey'/'station_landmarks.json'),
                '--workers',str(a.workers),'--output-root',str(product),'--fold',str(a.fold)]
    if a.crossfit_five:
        command+=['--crossfit-five']
    if a.cameras:
        command += ['--cameras',*a.cameras]
    if a.first is not None:
        command += ['--first',str(a.first),'--last',str(a.last)]
    if a.check:
        command += ['--check']
    print(folder,flush=True)
    save(folder/'invocation.json',dict(version=VERSION, check=a.check, started=started.isoformat(),
         mounts=mounts, command=command, workers=a.workers, cpus=sorted(os.sched_getaffinity(0))))
    begin = time.perf_counter()
    state = dict(version=VERSION,check=a.check,complete=False)
    try:
        result = subprocess.run(command, env=env)
        state['returncode'] = result.returncode
        result.check_returncode()
        if not a.check:
            stats = json.loads((folder/'data'/'status.json').read_text(encoding='utf8'))
            required = ([folder/'data'/f'fold_{i}'/'measurements.npz' for i in range(5)] if a.crossfit_five
                        else [folder/'data'/'measurements.npz'])
            if not stats['complete'] or not all(p.is_file() for p in required):
                raise RuntimeError('测量未产生完整的封存记录')
        state['complete'] = True
    finally:
        state.update(wall_seconds=time.perf_counter()-begin, end=now().isoformat())
        save(folder/'status.json',state)


if __name__ == '__main__':
    main()
