"""v11 的训练边界和独立验证。先固定几何和统计规则，再对每个留出时段从头检索。"""
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from black_data import CAMERAS, FRAMES, archive, checked, holdout, load, report, stamp
from black_pool import Pool
from black_build import optimize
from black_train import references
from black_replay import Policy, Atlas, diagnostics
from black_group import check, parallel, overlap, score
from black_sparse import sections
from black_audit import review
from black_world import gauges, release
from black_crosscheck import camera_check
from black_export import export
from verify_geometry import distribution


CONTROL = Policy(conditional=True)
TARGET = Policy(conditional=True, profile=True)
RIGID_SCALE = .8
METRIC_TOLERANCE = .004
EPIPOLAR_TOLERANCE = 1.5
TIMEBASE = 1e9


def read_config(path):
    return json.loads(checked(path).read_text(encoding='utf8'))


def atlas(root):
    return Atlas.restore(load(root/'开发建图'/'结构起点'/'检索.npz'))


def compute(pool, data, bank, cameras, policy, workers):
    model = references(data, bank, policy, metric_length=METRIC_TOLERANCE, pixels=EPIPOLAR_TOLERANCE)
    return parallel(pool, model, cameras, policy, workers=workers, engine=sections)


def group(name):
    ids = list(range(len(CAMERAS)))
    if name == 'main':
        return ids
    for i in ids:
        if name == f'only{i}':
            return [i]
        if name == f'except{i}':
            return [j for j in ids if j != i]
    raise ValueError('未知机位集合')


def parameters():
    return dict(primary=asdict(TARGET), control=asdict(CONTROL), metric_tolerance_m=METRIC_TOLERANCE,
                epipolar_tolerance_px=EPIPOLAR_TOLERANCE, structure_scale_px=RIGID_SCALE,
                first_frame=int(FRAMES[0]), last_frame=int(FRAMES[-1]), timebase_hz=TIMEBASE,
                cameras=list(CAMERAS), holdout=FRAMES[holdout(FRAMES)].tolist(),
                calibration={'stride':4, 'method':'EKD', 'static_weight':4.})


def develop(root, opt):
    """输入本次开发建图，校验构型和机位后使用开发帧估计参数。"""
    t = perf_counter()
    cfg = read_config(root/'建图完成.json')
    pool = Pool(root/'原图'/'static', mode='development')
    if not np.array_equal(cfg['development'], pool.frames):
        raise ValueError('建图时段与当前项目不一致')
    out = root/'黑点模型'
    out.mkdir()
    bank = atlas(root)
    seed = load(root/'开发建图'/'新构型.npz')
    model = parameters()
    control = compute(pool, seed, bank, group('main'), CONTROL, opt['workers'])
    archive(out/'开发对照.npz', **control)
    report(out/'初步定位.json', score(control))
    if cfg['camera_reference']:
        fixed = control
        camera_file = root/'开发建图'/'镜头与结构'/'cameras.npz'
        mode = '外部相机固定'
    else:
        from calib_systematic import refine
        lens = refine(control, root/'原图'/'anchor'/'cameras.npz', out/'光学修正', **model['calibration'])
        fixed = dict(control, **lens)
        camera_file = out/'光学修正'/'cameras.npz'
        mode = '独立基座加开发黑点'
    reestimated, trace = optimize(fixed, fixed['T'], fixed['P'], int(seed['fixed']), scale=RIGID_SCALE)
    np.testing.assert_array_equal(control['ids'], reestimated['ids'])
    np.testing.assert_array_equal(control['obs'], reestimated['obs'])
    check(pool, reestimated)
    archive(out/'不改指派联合拟合.npz', **reestimated)
    report(out/'原指派对照.json', dict(original=score(control), optics=score(fixed),
                                 joint=score(reestimated), trace=trace))
    trained = dict(T=reestimated['T'], P=reestimated['P'], body=reestimated['body'],
                   fixed=seed['fixed'], sparse=seed['sparse'])
    archive(out/'构型.npz', **trained)
    basis = gauges(reestimated, camera_file)
    archive(out/'坐标.npz', **basis)
    report(out/'坐标定义.json', basis)
    report(out/'参数与评估规则.json', dict(version='v11', ended=stamp(), settings=model,
           camera_mode=mode, development=pool.frames, elapsed_seconds=perf_counter()-t,
           evaluation=[
            '使用同一建图身份、原始相机和同步时刻。对照和主方案均在分段重置后独立求解。',
            '报告指派总数、同一身份交集、同一暗峰交集以及争议计数。缺帧不抵消，保留率 95% 只作纯黑点参考。',
            '实测坐标不替换为模型投影。重投影和留机误差分别给出中位、95 分位、最大值和 1 px 内比例。',
            '逐时段独立重启。开发段允许估计构型，留段只读取冻结构型。每组相机只使用自身当次暗峰。',
            '留机对照包括直接三角测量和刚体投影。单机独立分配身份后才与其余相机的预测相减。',
            '竞争、漏测和不可观测均保留。重获为算法编号上的重获，跨方法冲突不冒充人工错配真值。']))


def verify_spec(root):
    spec = read_config(root/'黑点模型'/'参数与评估规则.json')
    if spec['settings'] != parameters() or spec['version'] != 'v11':
        raise ValueError('本次求解与封存协议不一致')
    return spec


def temporal_slice(data, rows):
    keys = ('body', 'T', 'P', 'cameras', 'wall_seconds')
    return {k:(value if k in keys else value[rows]) for k,value in data.items()}


def interleave(a, b):
    """开发和留出必须是相同身份、相同机位的两个互斥解，只有按帧号拼接。"""
    if set(a) != set(b) or holdout(a['frames']).any() or not holdout(b['frames']).all():
        raise ValueError('开发和独立留出发生交叉')
    order = np.argsort(np.r_[a['frames'], b['frames']])
    out = {}
    for k in a:
        if k in ('body', 'T', 'P', 'cameras'):
            np.testing.assert_array_equal(a[k], b[k])
            out[k] = a[k]
        elif k == 'wall_seconds':
            out[k] = float(a[k])+float(b[k])
        else:
            out[k] = np.concatenate([a[k], b[k]], axis=0)[order]
    np.testing.assert_array_equal(out['frames'], FRAMES)
    return out


def differences(control, primary):
    results = {}
    for name, rows in [('all', np.ones(len(FRAMES), bool)), ('development', ~holdout(FRAMES)),
                       ('holdout', holdout(FRAMES))]:
        a, b = temporal_slice(control, rows), temporal_slice(primary, rows)
        summary = overlap(a, b)
        ca, cb = a['ids'] >= 0, b['ids'] >= 0
        fa, fb = ca & ~a['ambiguous'], cb & ~b['ambiguous']
        m = int(max(fa.sum(), fb.sum()))
        summary['undisputed'] = dict(control=int(fa.sum()), current=int(fb.sum()), best=m,
                    ratio=float(fb.sum()/m) if m else None, common=int((fa & fb).sum()),
                    same_peak=int((fa & fb & (a['ids'] == b['ids'])).sum()))
        common = ca & cb & (a['ids'] == b['ids'])
        summary['common_peak_before'] = distribution(diagnostics(a)[common], pixels=True)
        summary['common_peak_after'] = distribution(diagnostics(b)[common], pixels=True)
        results[name] = summary
    return results

def estimate(root, opt, view):
    """只读冻结结果，各相机组在给定的可见观测范围内独立求解。"""
    started = perf_counter()
    verify_spec(root)
    out = root/'分组测量'/view
    out.mkdir(parents=True)
    pool = Pool(root/'原图'/'static',mode='full')
    bank = atlas(root)
    frozen = load(root/'黑点模型'/'构型.npz')
    choices = group(view)
    result = compute(pool, frozen, bank, choices, TARGET, opt['workers'])
    archive(out/'逐帧观测.npz', **result)
    summary = score(result)
    if view == 'main':
        prior = load(root/'黑点模型'/'开发对照.npz')
        seed = load(root/'开发建图'/'新构型.npz')
        held = Pool(root/'原图'/'static',mode='holdout')
        baseline_held = compute(held, seed, bank, choices, CONTROL, opt['workers'])
        control = interleave(prior, baseline_held)
        check(pool, control)
        archive(out/'全段对照.npz', **control)
        report(out/'同身份比较.json', dict(control=score(control), primary=summary,
                                     overlap=differences(control,result)))
    report(out/'本组统计.json', dict(group=view, camera_names=[CAMERAS[i] for i in choices],
           performance=summary, inference_wall_s=result['wall_seconds'], total_seconds=perf_counter()-started,
           start_from_image_batches=True, frame_count=len(pool.frames), end=stamp()))


def read_group(root, name, data):
    base = root/'分组测量'/name
    meta = read_config(base/'本组统计.json')
    cams = group(name)
    if meta['group'] != name or meta['camera_names'] != [CAMERAS[i] for i in cams]:
        raise ValueError('留出组来源与当前配置不一致')
    v = load(base/'逐帧观测.npz')
    for k in ['T', 'P', 'body']:
        np.testing.assert_array_equal(v[k], data[k])
    np.testing.assert_array_equal(v['cameras'], cams)
    np.testing.assert_array_equal(v['frames'], FRAMES)
    return v


def finalize(root, opt):
    """所有组独立成功后才写封存记录，任何未解时刻随表保留。"""
    started = perf_counter()
    spec = verify_spec(root)
    model = root/'黑点模型'
    data = load(model/'构型.npz')
    basis = load(model/'坐标.npz')
    pool = Pool(root/'原图'/'static',mode='full')
    main = read_group(root, 'main', data)
    n = len(CAMERAS)
    others = [read_group(root, f'except{i}', data) for i in range(n)]
    single = [read_group(root, f'only{i}', data) for i in range(n)]
    out = root/'纯黑点成果'
    out.mkdir()
    camera_check(data['T'], data['P'], data['body'], pool, main, single, others, out/'独立留机')
    del others, single
    coverage = review(pool, main, out/'身份审核')
    source = out/'全段世界坐标.npz'
    fixed = release(main, basis, source)
    metric = '基线定尺，单位为米' if spec['camera_mode']=='独立基座加开发黑点' else '沿用输入的米制机位'
    export(source, out/'逐点回放', scope='frozen', definition=str(basis['definition']), unit='m',
           metric=metric, timebase=TIMEBASE, input_root=opt['input'])
    report(out/'相机与坐标.json', dict(version='v11', names=CAMERAS, T=fixed['T'],P=fixed['P'],
           convention='世界到相机，图像原点为左上角像素中心，横向向右，纵向向下，从 0 计数。',
           parameters='fx fy cx cy k1 k2 p1 p2 k3', basis=basis, clock_hz=TIMEBASE,
           rotation='右手主动旋转，机体代理轴到世界系。矩阵为 Rz(偏航) Ry(俯仰) Rx(横滚)。'))
    count = read_config(root/'原图'/'static'/'pipeline_complete.json')
    acquisition = read_config(root/'原图'/'input.json')
    if not (count['images'] == len(CAMERAS)*len(FRAMES) == acquisition['images']):
        raise ValueError('原图数量与最终报告不一致')
    report(root/'封存.json', dict(version='v11', sealed=stamp(), protocol=spec, result=out,
           coverage=coverage, input_root=opt['input'], input_bytes=acquisition['bytes'],
           images=count['images'], detection_s=count['detection_seconds'], comparison_s=count['comparison_seconds'],
           tracking_s=main['wall_seconds'], evaluation_export_s=perf_counter()-started,
           primary='分组测量/main/逐帧观测.npz', control='分组测量/main/全段对照.npz',
           conditions=['独立原始标定给出米制尺度，基线稳定为假设。', '机体轴由黑点确定，未使用重心、机头或轮廓。',
           '留机时开发构型与静态标定共享，图像观测和逐帧求解不共享。留段相机和身份构型均未重估。',
           '无人工全帧身份真值。未解、局部秩、重识别、身份分歧和所有残差均保留。']))
