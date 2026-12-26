"""从本版只读源码、固定权重和本次原图建立新任务。每次均在看不到旧记录的独立挂载视图中执行。"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import json
import os
import subprocess
import sys
import time

VERSION = 'v8.12'
HERE = Path(__file__).resolve().parents[1]
ZONE = timezone(timedelta(hours=8))


def now():
    return datetime.now(ZONE).isoformat(timespec='microseconds')


def log(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)


def disk():
    a = dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())
    return {k:int(a[k]) for k in ('read_bytes','rchar','write_bytes')}


def clean_file(path, root):
    if path.is_symlink() or not path.is_file() or not path.resolve(strict=True).is_relative_to(root):
        raise ValueError('需要独立的只读文件 ' + str(path))
    return path


def protected(path):
    # 运行程序只接受选定原始标定，不允许从既有结果目录读入标定或查询。
    actual = path.resolve(strict=True)
    if any(s in {'results', 'tmp', 'artifacts', 'predictions'} for s in actual.parts):
        raise ValueError('不能以历史结果为输入')
    return actual


def run(args, plan, workspace, out, scratch):
    board = plan['family'] == 'board'
    cameras = args.cameras
    if args.check and not board and not cameras:
        cameras = ['view1','view2','view3','view4']
    single = board and not cameras
    if cameras and (len(set(cameras)) != len(cameras) or len(cameras) < 2 or
                    any(not c or Path(c).name != c or c in ('.','..') for c in cameras)):
        raise ValueError('需要唯一相机目录名')
    if not board and len(cameras) != 4:
        raise ValueError('历史飞机跟踪器固定使用原四机')
    if args.manual and not plan['queries']:
        raise ValueError('此算法不使用人工初始化')
    if args.manual and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise ValueError('原图点选需要可用的图形会话')
    if not args.check and not single and not args.camera_source:
        raise ValueError('需要独立原始标定 --camera-source')
    if not args.check and not board and not args.landmarks:
        raise ValueError('现场标定需 --landmarks 指定固定孔和格点手标文件')
    if board and args.landmarks:
        raise ValueError('三标记不能用飞机场地标定')
    if single and args.camera_source:
        raise ValueError('单机三标记没有独立的三维深度')
    if not args.check and args.server and os.environ.get('BLACK_GPU_JOB') != '1':
        raise PermissionError('服务器任务需预先获得同锁 GPU 调度')
    command = ['bwrap','--die-with-parent','--ro-bind','/','/','--tmpfs',str(workspace),
               '--dev','/dev','--proc','/proc','--chdir',str(HERE)]
    mounts = []

    def attach(src, dest, writable=False, report=True):
        actual = src.resolve(strict=True)
        if (not dest.is_relative_to(HERE) and dest not in (out, scratch)) or '..' in dest.parts:
            raise ValueError('挂载范围超出版本目录')
        if writable and actual not in (out, scratch):
            raise PermissionError('只允许写入本次新建目录')
        command.extend(['--bind' if writable else '--ro-bind', str(actual), str(dest)])
        if report:
            mounts.append(dict(path=str(actual), target=str(dest.relative_to(workspace)), write=writable))

    if not args.check:
        for name in ('nvidia0','nvidiactl','nvidia-uvm','nvidia-uvm-tools'):
            command.extend(['--dev-bind', '/dev/'+name, '/dev/'+name])
    attach(HERE/'programs', HERE/'programs')
    attach(HERE/'configs', HERE/'configs')
    attach(out, out, True)
    attach(scratch, scratch, True)
    python = Path(sys.executable)
    paths = [HERE/'programs']
    if args.server:
        # 仅加载第三方运行库。已安装的其他版本及其工作文件不进入子进程。
        if not (args.python and args.package_root and args.vision_dir):
            raise ValueError('使用服务器分离环境须提供 --python、--package-root 和 --vision-dir')
        python = args.python.absolute()
        packages = protected(args.package_root)
        opencv = protected(args.vision_dir)
        for component in ('cv2', 'opencv_python.libs'):
            attach(opencv/component, HERE/'dependencies'/'vision'/component)
        paths.append(HERE/'dependencies'/'vision')
        for component in plan['packages']:
            attach(packages/component, HERE/'dependencies'/component)
            paths.append(HERE/'dependencies'/component)
    elif args.python or args.package_root or args.vision_dir:
        raise ValueError('指定服务器分离环境需启用 --server')
    if python.resolve(strict=True).is_relative_to(workspace):
        raise ValueError('解释器需在隔离项目以外的独立软件环境')
    count = 0
    if not args.check:
        raw = protected(args.input or HERE/'inputs')
        models = protected(args.models or workspace/'Model')
        if not raw.is_dir() or not models.is_dir():
            raise ValueError('原图与权重须为独立目录')
        for path in plan['weights']:
            attach(clean_file(models/path, models), HERE/'Model'/path)
        if not single:
            calibration = protected(args.camera_source)
            if calibration.suffix.lower() != '.json':
                raise ValueError('标定必须为原始相机 JSON 文件')
            if not board and calibration.name != 'cameras_raw4096.json':
                raise ValueError('需要 A306 原始内参和光心文件 cameras_raw4096.json')
            attach(calibration, HERE/'raw_camera.json')
            if not board:
                landmarks = protected(args.landmarks)
                if landmarks.suffix.lower() != '.json' or not landmarks.is_file():
                    raise ValueError('场地固定点应为独立 JSON 文件')
                attach(landmarks, HERE/'station_landmarks.json')
        if board:
            for cam in cameras or ['']:
                source = raw/cam
                if source.is_symlink():
                    raise ValueError('相机目录不能重定向')
                files = sorted(source.glob('Pic_*.bmp'))
                if not files:
                    raise ValueError('没有原始标记图')
                for file in files:
                    attach(clean_file(file, raw), HERE/'input'/cam/file.name, report=False)
                count += len(files)
        else:
            for cam in cameras:
                source = raw/cam
                if source.is_symlink():
                    raise ValueError('相机目录不能重定向')
                attach(clean_file(source/'frames.csv', raw), HERE/'input'/cam/'frames.csv')
                from field_frames import exposures
                selected = set(range(args.first, args.last+1))
                for frame in sorted(selected.union(exposures())):
                    name = f'frame_{frame:06d}.bmp'
                    attach(clean_file(source/name, raw), HERE/'input'/cam/name, report=False)
                    count += 1
    env = dict(HOME=scratch, TMPDIR=scratch, PYTHONPATH=os.pathsep.join(map(str, paths)),
               PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', TZ='Asia/Shanghai',
               XDG_CACHE_HOME=scratch/'cache', CUDA_CACHE_PATH=scratch/'cuda', MPLCONFIGDIR=scratch/'mpl',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', RUN_SCRATCH=scratch,
               ACTIVE_CAMERAS=json.dumps(cameras, ensure_ascii=False))
    if args.check:
        env['CUDA_VISIBLE_DEVICES'] = ''
    for key, value in env.items():
        command.extend(['--setenv', key, str(value)])
    job = dict(version=VERSION, plan=plan, started=now(), first=args.first, last=args.last,
               workers=args.workers, input=None if args.check else str(raw),
               raw_images=count, manual=args.manual, cameras=cameras, mounts=mounts, check=args.check)
    log(out/'invocation.json', job)
    phased = os.environ.get('BLACK_GPU_PHASED') == '1' and not args.check
    if 'BLACK_GPU_CONTROL' in os.environ:
        command.extend(['--unsetenv', 'BLACK_GPU_CONTROL'])
    if phased:
        # 控制目录由外层调度独占，既不挂载到隔离视图，也不传给计算程序。
        control = Path(os.environ['BLACK_GPU_CONTROL'])
        pool = workspace / 'flightlab/work/black11/main/split_pool'
        if (control.parent != pool or control.resolve(strict=True) != control or
                not control.is_dir() or control.stat().st_uid != os.geteuid() or
                any(control.is_relative_to(m['path']) or Path(m['path']).is_relative_to(control)
                    for m in mounts)):
            raise ValueError('调度目录须为未挂载的本次独立实体目录')
        if (out.resolve(strict=True) != out or not out.is_dir() or
                not out.is_relative_to(workspace) or '\n' in str(out) or '\r' in str(out)):
            raise ValueError('输出路径不能重定向')
        with (control / 'output.path').open('x', encoding='utf8') as stream:
            stream.write(str(out) + '\n')
        command.extend(['--setenv', 'BLACK_GPU_PHASED', '1'])
    command.extend([str(python), '-Bu', str(HERE/'programs'/'compute.py'), str(out)])
    status = subprocess.run(command).returncode
    if phased:
        # 只在整个隔离进程已退出后交还显卡，即使它以非零状态退出。
        log(out / 'gpu.done', dict(version=VERSION, finished=now(), returncode=status))
    if status != 0:
        raise ChildProcessError(f'计算失败，退出码 {status}')


def main():
    plan = json.loads((HERE/'configs'/'version.json').read_text(encoding='utf-8'))
    if plan['name'] != VERSION:
        raise ValueError('算法与版本配置不对应')
    p = argparse.ArgumentParser(description=VERSION + ' ' + plan['method'])
    p.add_argument('--input', type=Path, help='原图根目录，默认使用本版 inputs')
    p.add_argument('--camera-source', type=Path, help='原始多机参数 JSON')
    p.add_argument('--landmarks', type=Path, help='本场地固定孔及标定格手标配置')
    p.add_argument('--models', type=Path, help='固定模型目录，默认是相邻 Model')
    p.add_argument('--output-root', type=Path, help='指定项目内的隔离输出位置，默认是本版目录')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--server', action='store_true', help='使用显式指定的服务器软件环境')
    p.add_argument('--python', type=Path, help='独立的 Python 解释器')
    p.add_argument('--package-root', type=Path, help='第三方包的安装根目录')
    p.add_argument('--vision-dir', type=Path, help='含 cv2 和 opencv_python.libs 的目录')
    p.add_argument('--check', action='store_true', help='只核查源码与运行库，不读取图像、权重或标定')
    p.add_argument('--workspace', type=Path, default=HERE.parent, help='隔离时隐藏的项目根目录')
    p.add_argument('--first', type=int, default=135)
    p.add_argument('--last', type=int, default=870)
    p.add_argument('--manual', action='store_true', help='在本次原图上重新点选查询')
    p.add_argument('--cameras', nargs='+', default=[], help='按标定顺序提供机位目录名，飞机需四机，三标记支持单机或同步多机')
    args = p.parse_args()
    if not (135 <= args.first <= args.last <= 870 and 1 <= args.workers <= 16):
        p.error('帧号或并发度超出支持范围')
    if plan['family'] in ('board','outline') and (args.first, args.last) != (135, 870):
        p.error('本版只接受完整原始序列')
    workspace = args.workspace.resolve(strict=True)
    if not HERE.is_relative_to(workspace) or HERE == workspace or len(workspace.parts) < 3:
        p.error('必须指定包含本版实体目录的项目根目录')
    stamp = datetime.now(ZONE).strftime('%Y%m%d_%H%M%S_%f')
    mode = '环境检查' if args.check else '独立重建'
    span = '原图全段' if plan['family'] == 'board' else f'frame_{args.first:06d}-frame_{args.last:06d}'
    label = f'{span}_{VERSION}_{mode}_{stamp}'
    target = HERE
    if args.output_root:
        location = args.output_root.resolve()
        if location != args.output_root.absolute() or not location.is_relative_to(workspace) or location == workspace:
            raise ValueError('输出根目录需位于项目内，路径中不能有软链接')
        target = location/VERSION
        if target.is_symlink():
            raise ValueError('不能向链接写入')
    for name in ('results','tmp'):
        if (target/name).is_symlink():
            raise ValueError('本版输出目录不能是链接')
    scratch = target/'tmp'/label
    scratch.mkdir(parents=True)
    out = scratch/'inspection' if args.check else target/'results'/label
    out.mkdir(parents=True)
    print(out, flush=True)
    start, before = time.perf_counter(), disk()
    status = dict(version=VERSION, mode=mode, started=now())
    try:
        run(args, plan, workspace, out, scratch)
        status['complete'] = True
    except BaseException as exc:
        status.update(complete=False, error=str(exc))
        raise
    finally:
        status.update(finished=now(), seconds=time.perf_counter()-start,
                      io_bytes={k:v-before[k] for k,v in disk().items()})
        log(out/'status.json', status)


if __name__ == '__main__':
    main()
