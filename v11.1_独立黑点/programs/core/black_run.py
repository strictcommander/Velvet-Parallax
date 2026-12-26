"""本版唯一的从零运行入口。默认从原图建图、逐点追踪、出三维表和回放并作逐机验证。"""
from pathlib import Path
from time import perf_counter
import argparse
import json
import os
import sys


def progress(root, step, elapsed, **counts):
    from datetime import datetime
    from black_data import ZONE, jsonable
    record = jsonable(dict(stage=step, wall_seconds=elapsed,
                           time=datetime.now(ZONE).isoformat(), **counts))
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with (root/'运行日志.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(line+'\n')
    print(line, flush=True)


def single(root, task, operation, *args, **kw):
    start = perf_counter()
    values = operation(*args, **kw)
    progress(root, task, perf_counter()-start)
    return values


def build(root, opt):
    """阶段内部的建图和校准不打开留出观测文件。"""
    from black_train import prepare
    from black_rank import build as build_ranking
    build_ranking(root/'投影库')
    from black_pool import Pool
    from black_replay import Policy
    from black_data import report
    pool = Pool(root/'原图'/'static', mode='development')
    external = opt.get('reference_camera') is not None
    station = root/'原图'/'anchor'/'cameras.npz'
    prepare(pool, station, root/'开发建图', Policy(), opt['workers'], keep_camera=external)
    report(root/'建图完成.json', dict(version='v11.1', source=station,
           camera_reference=external, development=pool.frames))


def freeze(root, opt):
    from black_protocol import develop
    develop(root, opt)


def solve(root, opt, view):
    from black_protocol import estimate
    estimate(root, opt, view)


def validate(root, opt):
    from black_protocol import finalize
    finalize(root, opt)


def stages(root, action, view=None):
    from black_data import CAMERAS, WORK, checked
    from black_extract import inspect
    full = action == 'all'
    if not root.is_relative_to(WORK.resolve()):
        raise ValueError('只允许使用本次工作目录')
    meta = json.loads(checked(root/'原图'/'configuration.json').read_text(encoding='utf-8'))
    base, cfg = inspect(root/'原图')
    opt = meta['args']
    if (not (base/'static'/'pipeline_complete.json').is_file() or meta['version'] != 'v11.1_独立黑点'
            or opt['workers'] != cfg['workers'] or tuple(cfg['cameras']) != CAMERAS):
        raise ValueError('原图、相机与当前运行配置不一致')
    if full or action == 'build':
        single(root, '仅开发时段建图', build, root, opt)
    if full or action == 'freeze':
        single(root, '开发估计与参数固定', freeze, root, opt)
    if full or action == 'solve':
        if view != 'main' and not full:
            raise ValueError('全机位命令不能指定留出组')
        single(root, '分段全机位解算', solve, root, opt, 'main')
    if full or action == 'exclude':
        groups = [mode+str(i) for i in range(len(CAMERAS)) for mode in ('only', 'except')]
        if not full and view not in groups:
            raise ValueError('单机用 only加序号，其余相机用 except加序号。序号从 0 开始')
        for name in (groups if full else [view]):
            single(root, '独立机位组 '+name, solve, root, opt, name)
    if full or action == 'publish':
        single(root, '几何核验和交付', validate, root, opt)


def main(argv=None):
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument('--cameras', nargs='+', help='按标定文件顺序给相机目录名，可放在命令末尾')
    selected, rest = pre.parse_known_args(sys.argv[1:] if argv is None else argv)
    if selected.cameras is not None:
        os.environ['FLIGHTLAB_CAMERAS_JSON'] = json.dumps(selected.cameras)
    from black_data import WORK, CAMERAS, camera_names, stamp
    from black_extract import arguments, start, extract, index, inspect
    if selected.cameras is not None and camera_names(selected.cameras) != CAMERAS:
        raise RuntimeError('相机配置必须先于几何模块导入')
    parser = argparse.ArgumentParser(description=__doc__, parents=[pre], allow_abbrev=False)
    subs = parser.add_subparsers(dest='action', required=True)
    arguments(subs.add_parser('all', help='必须从未使用的新目录开始'))
    for stage in ('build', 'freeze', 'solve', 'exclude', 'publish'):
        q = subs.add_parser(stage, help='复用本次运行的分步入口，不可跨版本或跨任务')
        q.add_argument('root', type=Path)
        if stage == 'exclude':
            q.add_argument('view')
    args = parser.parse_args(rest)
    if args.action == 'all':
        root = ((WORK/'main'/('v11.1_独立原图_'+stamp())) if args.output is None
                else args.output.resolve())
        if not root.is_relative_to(WORK.resolve()) or root == WORK.resolve():
            raise ValueError('只能写入本轮专用目录')
        root.mkdir(parents=True, exist_ok=False)
        args.output = root/'原图'
        target = single(root, '校验原图和独立标定', start, args)
        _, cfg = inspect(target)
        for n in range(len(cfg['jobs'])):
            single(root, f'全图检测 {n}', extract, target, n)
        single(root, '原图索引', index, target)
    else:
        root = args.root.resolve(strict=True)
    stages(root, args.action, getattr(args, 'view', 'main'))


if __name__ == '__main__':
    main()
