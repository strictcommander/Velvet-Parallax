"""仅挂载本包中的纯黑点程序、第三方软件和本次许可的只读原始输入。"""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


PACKAGE = Path(__file__).resolve().parents[1]
ZONE = timezone(timedelta(hours=8))


# 沙盒内只装载本包代码，编译并绑定本次检查专用的原生库。
ENVIRONMENT = """
from pathlib import Path
from importlib import import_module
import black_data as data
import black_rank
import verify_fast_build as peaks
import verify_fast_spots as spots

home = Path(data.__file__).resolve().parent
loaded = []
for path in sorted(home.glob('*.py')):
    module = import_module(path.stem)
    if Path(module.__file__).resolve() != path:
        raise ImportError('模块来源不属于本包 '+path.stem)
    loaded.append(path.name)
if (data.ROOT/'input').exists() or (data.ROOT/'survey').exists():
    raise RuntimeError('环境检查不能加载测量文件')
folder = peaks.NATIVE.parent
peaks.build()
spots._comparison()
black_rank.build(folder/'rank')
black_rank.bind(folder/'rank')
versions = {name:str(import_module(name).__version__) for name in ('numpy','cv2','scipy','pycolmap')}
data.report(folder/'环境.json',dict(modules=loaded,versions=versions,cameras=data.CAMERAS))
"""


def exact(path, base):
    path = Path(path).absolute()
    if path.resolve(strict=True) != path or not path.is_relative_to(base):
        raise ValueError(f'要求工作区内的实体路径 {path}')
    return path


def save(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument('--workspace', type=Path, default=PACKAGE.parent)
    cli.add_argument('--venv', type=Path, default=Path(sys.prefix))
    cli.add_argument('--software', type=Path, help='单独安装 SciPy 与 pycolmap 时给出软件目录')
    cli.add_argument('--output-root', type=Path, default=PACKAGE/'results')
    cli.add_argument('--cameras', nargs='+')
    cli.add_argument('--workers', type=int, choices=range(1, 9), default=6)
    cli.add_argument('--batch', type=int, default=32)
    cli.add_argument('--check', action='store_true', help='只检查独立环境，不挂原图和标定')
    args = cli.parse_args()
    root = args.workspace.resolve(strict=True)
    if root == Path('/') or root == PACKAGE or not PACKAGE.is_relative_to(root):
        raise ValueError('工作区必须是本包上层的独立目录')
    source = exact(PACKAGE/'programs'/'core', PACKAGE)
    cfg = json.loads(exact(PACKAGE/'configs'/'version.json', PACKAGE).read_text(encoding='utf-8'))
    files = sorted(p.name for p in source.iterdir() if p.is_file() and not p.is_symlink())
    if cfg['name'] != 'v11.1' or sorted(cfg['files']) != files or len(files) != len(list(source.iterdir())):
        raise ValueError('程序目录和本版文件清单不一致')
    if args.batch < 1:
        raise ValueError('批量大小必须为正')
    venv = exact(args.venv, root)
    if venv == root or not (venv/'pyvenv.cfg').is_file() or not (venv/'bin'/'python').is_file():
        raise ValueError('需要独立 Python 虚拟环境')
    output = exact(args.output_root, root)
    if not output.is_dir() or output in (root, PACKAGE) or any(
            output.is_relative_to(p) for p in (root/'input', root/'Calibration', venv, source)):
        raise ValueError('需要独立的输出目录')

    # 隐藏整个项目工作区，再在包内构造原程序期望的目录结构。路径匹配无需改动算法源码。
    virtual = PACKAGE
    code = virtual/'flightlab'/'black'
    work = virtual/'flightlab'/'work'/'black11'
    command = ['bwrap', '--die-with-parent', '--ro-bind', '/', '/', '--tmpfs', str(root),
               '--dev', '/dev', '--proc', '/proc', '--chdir', str(virtual)]
    mounts = []

    def attach(src, dst, write=False):
        src = exact(src, root)
        if not dst.is_relative_to(virtual) or '..' in dst.parts:
            raise ValueError('隔离映射越界')
        mounts.append(dict(source=str(src), target=str(dst), write=write))
        command.extend(['--bind' if write else '--ro-bind', str(src), str(dst)])

    attach(source, code)
    attach(venv, virtual/'env')
    paths = [str(code)]
    if args.software:
        software = exact(args.software, root)
        for name in ('scipy', 'pycolmap'):
            info, = software.glob(name+'-*.dist-info')
            for part in (name, name+'.libs', info.name):
                attach(software/part, virtual/'software'/part)
        paths.append(str(virtual/'software'))
    if not args.check:
        raw = exact(root/'input', root)
        attach(raw, virtual/'input')
        for name in ('cameras_raw4096.json', 'station_landmarks.json', 'station_regions.json'):
            attach(root/'Calibration'/'independent'/name, virtual/'survey'/name)
    stamp = datetime.now(ZONE).strftime('%Y%m%d_%H%M%S_%f')
    folder = output/(('v11.1_环境核对_' if args.check else 'v11.1_独立原图_')+stamp)
    folder.mkdir(mode=0o700)
    (folder/'tmp').mkdir(mode=0o700)
    job = work/'main'/folder.name
    attach(folder, job, write=True)
    tmp = str(job/'tmp')
    env = dict(PATH='/usr/bin:/bin', TMPDIR=tmp, HOME=tmp, XDG_CACHE_HOME=tmp, TZ='Asia/Shanghai',
               LANG='C.UTF-8', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
               PYTHONPATH=os.pathsep.join(paths), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1')
    command += [str(virtual/'env'/'bin'/'python'), '-Bu']
    if args.check:
        command += ['-c', ENVIRONMENT]
        if args.cameras:
            env['FLIGHTLAB_CAMERAS_JSON'] = json.dumps(args.cameras)
        env['FLIGHTLAB_NATIVE_DIR'] = str(job/'native')
    else:
        survey = virtual/'survey'
        command += [str(code/'black_run.py'), 'all', '--camera-source', str(survey/'cameras_raw4096.json'),
                    '--landmarks', str(survey/'station_landmarks.json'), '--regions', str(survey/'station_regions.json'),
                    '--input', str(virtual/'input'), '--output', str(job/'black'),
                    '--batch', str(args.batch), '--workers', str(args.workers)]
        if args.cameras:
            command += ['--cameras', *args.cameras]
    print(folder, flush=True)
    save(folder/'invocation.json', dict(version='v11.1', start=stamp, check=args.check, mounts=mounts,
                                      command=command, cameras=args.cameras, workers=args.workers))
    start = perf_counter()
    result = subprocess.run(command, env=env)
    files = ('native/peaks.so', 'rank/rank.so', '环境.json') if args.check else ('black/封存.json',)
    success = result.returncode == 0 and all((folder/name).is_file() for name in files)
    save(folder/'status.json', dict(complete=success, returncode=result.returncode,
                                  wall_seconds=perf_counter()-start, end=datetime.now(ZONE).isoformat()))
    result.check_returncode()
    if not success:
        raise RuntimeError('独立任务未产生完成凭据')


if __name__ == '__main__':
    main()
