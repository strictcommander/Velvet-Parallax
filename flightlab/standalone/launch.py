"""每次从原图启动一次独立进程。只挂载本版本代码、必需模型、原图、原始标定和本次新目录。"""
from dataclasses import replace
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import json
import os
import re
import subprocess
import sys
import time
from catalogue import PLANS, AIR, BASE, LAB, MOSE, PILOTS, PACKAGES

ZONE = timezone(timedelta(hours=8))
WORK = LAB/'work'/'black11'/'speed'/'standalone'
SOURCE = LAB/'standalone'
VENDOR = BASE/'单点跟踪'/'预训练对比_20261217'
PYTHON = BASE/'MoSE3'/'.venv'/'bin'/'python'
WHITE = BASE/'WhiteMarkerDetection'
# 旧重放接口保留原实验编号，固定映射到新实体目录，避免与白点 v11 混用。
BLACK = {'v11': BASE/'BlackMarkerDetection'/'v1',
         'v11.1': BASE/'BlackMarkerDetection'/'v1.1'}
PLANS = dict(PLANS)
for version, package in BLACK.items():
    PLANS[version] = replace(PLANS['v11'], name=version,
                             source=str((package/'programs'/'core'/'black_run.py').relative_to(BASE)))


def black_entry(version):
    """校验所选版本的实体清单，只挂载该包的核心程序。"""
    package = BLACK[version]
    files = package/'programs'/'core'
    entry = package/'programs'/'run.py'
    manifest = package/'configs'/'version.json'
    for path in (files, entry, manifest):
        if path.resolve(strict=True) != path:
            raise ValueError('该版本需要独立的实体程序与配置')
    spec = json.loads(manifest.read_text(encoding='utf-8'))
    actual = sorted(p.name for p in files.iterdir())
    if (spec['name'] != version or spec['files'] != actual or 'black_run.py' not in actual
            or any(p.is_symlink() or not p.is_file() for p in files.iterdir())):
        raise ValueError('版本程序和清单不一致')
    return entry, files


def independent(path):
    source = path.resolve(strict=True)
    if not source.is_relative_to(BASE) or path.absolute() != source:
        raise PermissionError('独立输入路径越界或含符号链接')
    for part in source.relative_to(BASE).parts[:-1]:
        if part in {'results', 'datasets', 'models', 'predictions', 'training', 'tmp', 'artifacts'} or re.match(r'^v[0-9]', part):
            raise PermissionError('禁止使用其他版本及历史运行记录作为输入')
    return source


def disk():
    io = dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())
    return {k: int(io[k]) for k in ('read_bytes', 'rchar', 'write_bytes')}


def now():
    return datetime.now(ZONE).isoformat(timespec='microseconds')


def save(path, data):
    with path.open('x', encoding='utf-8') as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2, allow_nan=False)


class Sandbox:
    environment = 'environment'

    def __init__(self, output, *, allow_devices=True):
        self.output = output
        self.command = ['bwrap', '--die-with-parent', '--ro-bind', '/', '/',
                        '--tmpfs', str(BASE), '--dev', '/dev', '--proc', '/proc', '--chdir', str(BASE)]
        if allow_devices and os.environ.get('BLACK_GPU_JOB') == '1':
            for node in ('nvidia0', 'nvidiactl', 'nvidia-uvm', 'nvidia-uvm-tools'):
                self.command.extend(['--dev-bind', '/dev/'+node, '/dev/'+node])
        self.manifest = []
        self.attach(output, output, writable=True)

    def attach(self, src, dst=None, *, writable=False, record=True):
        src = Path(src)
        dst = Path(dst) if dst is not None else src
        real = src.resolve(strict=True)
        if not dst.is_relative_to(BASE) or '..' in dst.parts or not real.is_relative_to(BASE):
            raise PermissionError('路径越界 ' + str(src))
        if writable and not real.is_relative_to(self.output):
            raise PermissionError('只能写入本次输出目录')
        self.command.extend(['--bind' if writable else '--ro-bind', str(real), str(dst)])
        if record:
            self.manifest.append(dict(source=str(real), target=str(dst), writable=writable))

    def code(self, source, dest=None):
        files = sorted(source.glob('*.py'))
        if not files:
            raise FileNotFoundError(source)
        for file in files:
            if not file.name.startswith(('test_', 'benchmark_', 'probe_')):
                self.attach(file, (dest or source)/file.name)

    def native_stage(self):
        stage = self.output/'native'
        stage.mkdir()
        (stage/'tmp').mkdir()
        (stage/'results').mkdir()
        return stage

    def programs(self, plan, a):
        self.attach(BASE/'MoSE3'/'.venv')
        if plan.family == 'black':
            # 项目树已被空目录遮蔽，沿用程序内部的虚拟路径，不读取共享算法目录。
            _, files = black_entry(plan.name)
            self.attach(files, LAB/'black')
            for name in ('scipy', 'pycolmap'):
                metadata, = (LAB/'lib').glob(name+'-*.dist-info')
                for package in (name, name+'.libs', metadata.name):
                    self.attach(LAB/'lib'/package)
            return
        self.attach(LAB/'lib')
        needed = ['catalogue', 'pipeline', 'field_calibration', 'field_frames', 'reconstruction']
        if plan.family == 'mose':
            needed += ['queries', 'independent_query']
        for name in needed:
            self.attach(SOURCE/(name + '.py'))
        if plan.family in ('scan', 'native'):
            stage = self.native_stage()
            ver = BASE/plan.name
            self.attach(stage, ver, writable=True)
            package = WHITE/plan.name
            self.code(package/'programs', ver/'programs')
            if plan.name == 'v6':
                for lib in ('packages','opencv'):
                    self.attach(package/'runtime_dependencies'/lib, ver/'runtime_dependencies'/lib)
                self.attach(package/'configs'/'default.json', ver/'configs'/'default.json')
            else:
                # 老版复用安装好的第三方软件。仅映射库及其动态链接文件，不挂入整个旧版本。
                for lib in ('scipy', 'scipy.libs'):
                    self.attach(package/'dependencies'/lib, ver/'dependencies'/lib)
                if (package/'runtime_dependencies').is_dir():
                    for lib in ('cv2', 'opencv_python.libs'):
                        self.attach(package/'runtime_dependencies'/lib, ver/'runtime_dependencies'/lib)

    def weights(self, plan, a):
        for weight in plan.weights:
            if weight == MOSE:
                self.attach(BASE/'MoSE3'/'repo')
                for fname in ('config.json', 'model.safetensors'):
                    self.attach(BASE/MOSE/fname)
            elif weight == 'v6/models/<validated>':
                model = a.trial or a.release
                trial = bool(a.trial)
                if (not model or Path(model).name != model or model in ('.', '..')
                        or (model in PILOTS) != trial or bool(a.release) == trial):
                    raise ValueError('正式模型和明确标记的试跑模型必须分开指定')
                folder = WHITE/'v6'/'models'/model
                virtual = BASE/'v6'/'models'/model
                if folder.resolve(strict=True) != folder:
                    raise ValueError('v6 模型目录越界')
                spec = folder/'model.json'
                if spec.resolve(strict=True) != spec:
                    raise ValueError('模型说明不允许链接到其他目录')
                meta = json.loads(spec.read_text(encoding='utf-8'))
                file = folder/meta['weights']
                required = 'pilot_evaluated' if trial else 'validated'
                if (meta['status'] != required or meta.get('label_source') != 'independent_reviewed_originals'
                        or meta.get('identity_order') != list(plan.identities)
                        or file.resolve(strict=True) != file or file.parent != folder
                        or file.suffix != '.pt' or not file.is_file()):
                    raise ValueError('v6 模型来源、正式资格或身份顺序不符合所选模式')
                self.attach(spec, virtual/spec.name)
                self.attach(file, virtual/file.name)
                if trial:
                    # 原程序只检查模型随附的试跑资格记录是否存在，不读取旧评测数值。
                    proof = folder/'evaluation.json'
                    if not proof.is_file() or proof.resolve() != proof:
                        raise ValueError('试跑模型缺少自身的独立评估记录')
                    self.attach(proof, virtual/proof.name)
            else:
                self.attach(BASE/weight)

    def inputs(self, plan, a):
        root = a.input.resolve(strict=True)
        if root != a.input.absolute() or not root.is_relative_to(BASE):
            raise ValueError('原图目录必须为本机项目中的实际路径')
        if plan.family == 'native' and root != BASE/'input':
            raise ValueError('原生四机程序须直接使用 input')
        if plan.family in ('mose', 'scan') and root != BASE/'input' and not root.is_relative_to(BASE/'input'):
            raise ValueError('多机原图须在独立 input 目录')
        independent(root)
        names = a.cameras if a.cameras else AIR
        count = 0
        if plan.family != 'black' and not a.current_cameras:
            from field_frames import exposures
            spec = independent(a.landmarks)
            self.attach(spec)
            for cam in names:
                for frame in exposures():
                    filename = f'frame_{frame:06d}.bmp'
                    source = independent(root/cam/filename)
                    self.attach(source, BASE/'field_input'/cam/filename, record=False)
        for camera in names:
            folder = root/camera
            if folder.resolve(strict=True) != folder:
                raise ValueError('相机目录不是独立原图目录')
            files = ['frames.csv', *(f'frame_{f:06d}.bmp' for f in range(a.first, a.last+1))]
            full = (a.first, a.last) == (135, 870)
            # 整段逐文件挂载加上标定曝光会超过 bwrap 的参数上限。只有精确清单才能整目录只读挂载。
            if full and {p.name for p in folder.iterdir()} != set(files):
                raise ValueError('整段相机目录应只含指定的原始图像和时钟文件 ' + camera)
            for name in files:
                file = folder/name
                if file.is_symlink() or not file.is_file():
                    raise ValueError('输入必须是无链接的普通文件 ' + str(file))
                if not full:
                    self.attach(file, record=name == 'frames.csv')
                count += int(name != 'frames.csv')
            if full:
                self.attach(folder)
        if a.current_cameras:
            cal = independent(a.current_cameras)
            if cal.name == 'cameras_raw4096.json' or cal.suffix.lower() != '.json' or not cal.is_relative_to(BASE/'Calibration'):
                raise ValueError('仅接受 Calibration 内现场独立测量的相机参数，原始 A306 外参须先按场地重标')
        else:
            if not a.camera_source:
                raise ValueError('多机重建需要 --camera-source 指定独立原始标定')
            cal = independent(a.camera_source)
            if cal.name != 'cameras_raw4096.json' and not (plan.family == 'black' and cal.suffix.lower() == '.zip'):
                raise ValueError('需要独立摄影测量原始标定包')
        self.attach(cal)
        if plan.family == 'black' and a.landmarks:
            self.attach(independent(a.landmarks))
        if a.regions:
            self.attach(independent(a.regions))
        return count


def command(plan, a, output, box):
    box.programs(plan, a)
    box.weights(plan, a)
    count = box.inputs(plan, a)
    home = output/box.environment
    home.mkdir()
    for key in ('tmp', 'cache', 'mpl', 'cuda'):
        (home/key).mkdir()
    paths = [LAB/'lib']
    python = PYTHON
    if plan.family == 'black':
        paths.insert(0, LAB/'black')
    env = dict(HOME=home, TMPDIR=home/'tmp', XDG_CACHE_HOME=home/'cache',
               CUDA_CACHE_PATH=home/'cuda', MPLCONFIGDIR=home/'mpl',
               PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               PYTHONPATH=os.pathsep.join(map(str, paths)), TZ='Asia/Shanghai',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if plan.family == 'black':
        env['FLIGHTLAB_CAMERAS_JSON'] = json.dumps(a.cameras)
    else:
        env['HISTORICAL_CAMERAS'] = json.dumps(a.cameras or AIR)
        env['HISTORICAL_INPUT'] = str(a.input.resolve())
    for key, val in env.items():
        box.command.extend(['--setenv', key, str(val)])
    if plan.family == 'black':
        args = [LAB/'black'/'black_run.py', 'all', '--camera-source', a.camera_source.resolve(),
                '--input', a.input.resolve(), '--output', output/'black', '--workers', a.workers,
                '--cameras', *a.cameras]
        if a.reference_camera:
            args += ['--reference-camera', a.reference_camera]
        else:
            args += ['--landmarks', a.landmarks.resolve(), '--regions', a.regions.resolve()]
    else:
        args = [SOURCE/'pipeline.py', output]
    return [*box.command, str(python), '-Bu', *map(str, args)], count


def packaged(plan, args):
    """在本版本实体程序中准备隔离环境。统一入口不导入其代码和历史输出。"""
    entry = WHITE/plan.source
    if entry.resolve(strict=True) != entry or entry.parent.parent != WHITE/PACKAGES[plan.name]:
        raise ValueError('实体版目录不独立')
    if not args.python or args.python.resolve(strict=True).is_relative_to(BASE):
        raise ValueError('实体版需用 --python 显式指定项目外的跟踪器解释器')
    if args.regions or args.release:
        raise ValueError('本版不支持其他版本的标定或训练配置')
    target = args.output or WORK/'实体版独立核验'
    if target.resolve() != target.absolute() or not target.resolve().is_relative_to(WORK):
        raise ValueError('实体版运行记录须写入本次独立工作区')
    vision = args.vision_dir or BASE/'MoSE3'/'.venv'/'lib'/'python3.13'/'site-packages'
    cmd = [sys.executable, '-Bu', entry, '--server', '--python', args.python,
           '--vision-dir', vision, '--package-root', args.package_root or VENDOR,
           '--workspace', BASE, '--output-root', target, '--models', BASE/'Model',
           '--workers', args.workers, '--first', args.first, '--last', args.last]
    if args.check:
        cmd.append('--check')
    else:
        board = plan.family == 'board'
        raw = args.input or BASE/('单点跟踪' if board else 'input')
        cmd += ['--input', independent(raw)]
        if args.camera_source:
            cmd += ['--camera-source', independent(args.camera_source)]
        if args.landmarks:
            cmd += ['--landmarks', independent(args.landmarks)]
        if args.manual:
            cmd.append('--manual')
        if args.manual_terminal:
            cmd.append('--manual-terminal')
        cameras = args.cameras or ([] if board else list(AIR))
        if cameras:
            cmd += ['--cameras', *cameras]
    return list(map(str, cmd))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('version', choices=['list', *PLANS])
    p.add_argument('--input', type=Path)
    p.add_argument('--camera-source', type=Path)
    p.add_argument('--current-cameras', type=Path, help='v1/v2 多机扩展，使用现场独立实测的相机 JSON，不能是 A306 初始标定')
    p.add_argument('--python', type=Path, help='分离式跟踪器的外部 Python 解释器')
    p.add_argument('--landmarks', type=Path, help='当前场地固定孔和格点的独立手标配置')
    p.add_argument('--check', action='store_true', help='实体版只核查运行环境')
    p.add_argument('--package-root', type=Path, help='实体版的第三方软件安装目录')
    p.add_argument('--vision-dir', type=Path, help='实体版 OpenCV 安装目录')
    p.add_argument('--output', type=Path, help='v7 至 v10.2 指输出父目录，其余版本指本次新目录')
    p.add_argument('--regions', type=Path, help='黑点独立标定的固定场景区域')
    p.add_argument('--reference-camera', help='v11 采用原始独立机位参考系时指定该机位，不能混用孔格重标参数')
    p.add_argument('--first', type=int, default=135)
    p.add_argument('--last', type=int, default=870)
    p.add_argument('--workers', type=int, default=6)
    model = p.add_mutually_exclusive_group()
    model.add_argument('--release', help='v6 已验证正式模型目录名')
    model.add_argument('--trial', choices=PILOTS, help='v6 按原程序试跑，结果不计作正式版')
    p.add_argument('--cameras', nargs='+', default=[])
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--manual', action='store_true', help='只用本次原图交互选点，禁止读入历史查询文件')
    selection.add_argument('--manual-terminal', action='store_true', help='三标记任务在交互终端按本次首图选点')
    a = p.parse_args()
    if a.version == 'list':
        print(json.dumps([plan.record() for plan in PLANS.values()], ensure_ascii=False, indent=2))
        return
    plan = PLANS[a.version]
    if a.manual_terminal and (plan.family != 'board' or a.check):
        p.error('--manual-terminal 仅适用于 v7.4 和 v7.5 的原图任务')
    if a.version == 'v6':
        if not (a.release or a.trial) or a.release in PILOTS:
            p.error('v6 必须明确指定正式 --release 或试跑 --trial，二者不能替代')
        if a.output and any(part.startswith('frame_') and '_v' in part for part in a.output.parts):
            p.error('v6 隔离审计拒绝历史结果样式的外层路径')
        if a.trial and a.output and '试跑' not in a.output.name:
            p.error('v6 试跑的自定义输出目录名须含“试跑”')
    elif a.trial or a.release:
        p.error('仅 v6 使用 --release 或 --trial')
    if a.current_cameras and (plan.family not in ('mose','scan') or a.camera_source or a.landmarks):
        p.error('现场独立相机 JSON 只用于 v1/v2 多机扩展，不能混用 A306 与固定孔格配置')
    if a.reference_camera and plan.family != 'black':
        p.error('参考相机选项只供 黑点独立入口')
    if a.version in PACKAGES:
        os.execv(sys.executable, packaged(plan, a))
    if plan.family == 'black' and a.check:
        entry, _ = black_entry(plan.name)
        target = a.output or WORK
        if target.resolve() != target.absolute() or not target.resolve().is_relative_to(LAB/'work'/'black11'):
            p.error('黑点版检查目录必须在本次工作区内')
        target.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, '-Bu', entry, '--workspace', BASE, '--software', LAB/'lib',
               '--output-root', target, '--check']
        if a.cameras:
            cmd += ['--cameras', *a.cameras]
        os.execv(sys.executable, list(map(str, cmd)))
    if a.check or a.python or a.package_root or a.vision_dir:
        p.error('此版不使用实体打包环境参数')
    if plan.family == 'native' and (len(AIR) != 4 or a.cameras):
        p.error('原生四机算法只接受原始四机目录')
    if plan.family in ('mose', 'scan'):
        a.cameras = a.cameras or list(AIR)
        if len(a.cameras) < 2:
            p.error('至少需要两个同步相机')
        if len(a.cameras) == 2 and not a.current_cameras:
            p.error('双机不能独立重估固定光心旋转，需 --current-cameras 提供独立实测的当前外参')
    if plan.family not in ('scan', 'black') and os.environ.get('BLACK_GPU_JOB') != '1':
        p.error('此版本使用 GPU，请先通过主对话的同锁 GPU 调度')
    if a.input is None:
        a.input = BASE/'input'
    if not 1 <= a.workers <= 16 or not 135 <= a.first <= a.last <= 870:
        p.error('帧号或并行度超出范围')
    if plan.family == 'black' and (a.first, a.last) != (135, 870):
        p.error('该版本按其自身的全段定义执行')
    if plan.family != 'black' and not a.current_cameras and (not a.landmarks or a.landmarks.suffix.lower() != '.json'):
        p.error('历史四机须提供 --landmarks 以当前原图重新求外参')
    if a.regions and (plan.family != 'black' or a.regions.suffix.lower() != '.json'):
        p.error('固定场景区域仅适用于 黑点独立 JSON')
    if a.manual and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        p.error('本次原图点击需要可用的图形会话')
    if a.manual and not plan.queries:
        p.error('该版本没有人工查询入口')
    if plan.family == 'black' and not a.cameras:
        a.cameras = json.loads(os.environ.get('FLIGHTLAB_CAMERAS_JSON', json.dumps(AIR)))
    if a.cameras and (plan.family not in ('black','mose','scan') or len(a.cameras) < 2 or
                      len(set(a.cameras)) != len(a.cameras) or
                      any(Path(c).name != c or c in ('.', '..') or not c for c in a.cameras)):
        p.error('多机入口需要不同相机的目录名，旧版专有求解器仅支持原四机')
    if plan.family == 'black':
        if not a.cameras:
            p.error('黑点版至少需要两台相机')
        if a.reference_camera:
            if a.regions or a.landmarks or a.reference_camera not in a.cameras:
                p.error('参考机位必须来自本次机位清单，不能混用场地手标配置')
        elif not a.regions or not a.landmarks or a.landmarks.suffix.lower() != '.json':
            p.error('黑点版需同时指定 --landmarks 和 --regions，或改用 --reference-camera')
    stamp = datetime.now(ZONE).strftime('%Y%m%d_%H%M%S_%f')
    name = f'frame_{a.first:06d}-frame_{a.last:06d}'
    if plan.name == 'v6':
        # 执行目录先写时间戳，避免与原程序禁止读取的既有结果目录同名。
        tag = f'v6_试跑_{a.trial}' if a.trial else 'v6_独立重建'
        output = a.output or WORK/tag/'results'/f'{stamp}_{name}_{tag}'
    else:
        output = a.output or WORK/f'{plan.name}_独立重建'/'results'/f'{name}_{plan.name}_独立重建_{stamp}'
    output = output.resolve()
    scope = (LAB/'work'/'black11').resolve() if plan.family == 'black' else WORK.resolve()
    if not output.is_relative_to(scope) or output == scope:
        p.error('输出须在独立重建工作区的新目录')
    output.mkdir(parents=True, exist_ok=False)
    print(output, flush=True)
    started = time.perf_counter()
    status = dict(version=a.version, started=now(), stage='starting')
    if plan.name == 'v6':
        status.update(model_name=a.trial or a.release,
                      mode='试跑' if a.trial else '正式', trial=bool(a.trial))
    try:
        box = Sandbox(output)
        cmd, count = command(plan, a, output, box)
        job = dict(plan=plan.record(), raw_images=count, mounts=box.manifest,
                   input=str(a.input.resolve()), camera_source=str(a.camera_source.resolve()) if a.camera_source else None,
                   first=a.first, last=a.last, workers=a.workers, release=a.release,
                   landmarks=str(a.landmarks.resolve()) if a.landmarks else None,
                   current_cameras=str(a.current_cameras.resolve()) if a.current_cameras else None,
                   reference_camera=a.reference_camera,
                   manual=a.manual, cameras=a.cameras, regions=str(a.regions.resolve()) if a.regions else None, started=status['started'])
        if plan.name == 'v6':
            job.update(trial=bool(a.trial), model_name=a.trial or a.release)
            if a.trial:
                job['plan']['excluded_from_release'] = job['plan'].pop('excluded_pilots')
                job['plan'].update(required_status='pilot_evaluated', verification='仅试跑，未验收为正式版',
                                   weights=[f'v6/models/{a.trial}'])
        save(output/'invocation.json', job)
        before = disk()
        code = subprocess.run(cmd).returncode
        status['io_bytes'] = {k: v-before[k] for k, v in disk().items()}
        if code:
            raise ChildProcessError(f'独立进程退出码 {code}')
        status.update(stage='complete')
    except BaseException as exc:
        status.update(stage='failed', error=str(exc)[:1500])
        raise
    finally:
        status.update(finished=now(), wall_seconds=time.perf_counter()-started)
        save(output/'status.json', status)


if __name__ == '__main__':
    main()
