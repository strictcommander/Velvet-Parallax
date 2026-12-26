"""v11.1 的训练边界和独立验证。先固定几何和统计规则，再对每个留出时段从头检索。"""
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
from black_identity import learn, connect, read_edges, shared_labels, reassign, SUPPORT, FLOOR
from verify_condition import condition_table
from black_summary import summarize
from black_rank import bind
from detect_disputes import evaluate_disputes, write_disputes
from calib_branches import refine_branches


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
                calibration={'stride':4, 'method':'EKD', 'static_weight':4.},
                joint={'method':'EKFD','static_weight':4.,'scale':RIGID_SCALE},
                identity={'opposite_stereo_times':SUPPORT,'appearance_correlation':FLOOR,
                          'minimum':5,'radius':6.,'margin':5.,'time_model':'闭环及单机外观互近'},
                branches={'minimum_stereo_rank':2,'leverage':.5,'scale_px':1.})


def develop(root, opt):
    """输入本次开发建图，校验构型和机位后使用开发帧估计参数。"""
    t = perf_counter()
    bind(root/'投影库')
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
    labels, votes = shared_labels(control, seed['sparse'])
    # 对照和主模型共享测量定义，独立重识别。只有主模型重估焦距。
    archive(out/'分步构型.npz',T=reestimated['T'],P=reestimated['P'],body=reestimated['body'],
            fixed=seed['fixed'],sparse=labels)
    if not cfg['camera_reference']:
        from black_joint import adjust
        reestimated, camera, info = adjust(reestimated, root/'原图'/'anchor'/'cameras.npz',
                                           int(seed['fixed']), **model['joint'])
        np.testing.assert_array_equal(control['ids'], reestimated['ids'])
        np.testing.assert_array_equal(control['obs'], reestimated['obs'])
        check(pool,reestimated)
        camera_file = out/'联合相机.npz'
        archive(camera_file, **camera)
        archive(out/'不改指派相机与结构.npz', **reestimated)
        report(out/'全量联合标定.json',dict(parameters=model['joint'],diagnostics=info,metrics=score(reestimated)))
    report(out/'反向共视.json',dict(initial=seed['sparse'],selected=labels,
                                 simultaneous_times=votes,index_origin=0))
    learn(pool, group('main'), out/'时间模型', opt['workers'])
    trained = dict(T=reestimated['T'], P=reestimated['P'], body=reestimated['body'],
                   fixed=seed['fixed'], sparse=labels)
    archive(out/'构型.npz', **trained)
    basis = gauges(reestimated, camera_file)
    archive(out/'坐标.npz', **basis)
    report(out/'坐标定义.json', basis)
    report(out/'参数与评估规则.json', dict(version='v11.1', ended=stamp(), settings=model,
           camera_mode=mode, development=pool.frames, elapsed_seconds=perf_counter()-t,
           evaluation=[
            '使用同一建图身份、原始相机和同步时刻。对照和主方案均在分段重置后独立求解。',
            '初始对照、分步标定和主模型由同一轮原图产生，以总观测最多者和无争议最多者分别作分母。',
            '主模型事先固定，不能用留段得分换模型。另以同机、同帧、同编号交集计算原身份保留率。',
            '报告指派总数、同一身份交集、同一暗峰交集以及争议计数。缺帧不抵消，保留率 95% 只作纯黑点参考。',
            '实测坐标不替换为模型投影。重投影和留机误差分别给出中位、95 分位、最大值和 1 px 内比例。',
            '逐时段独立重启。开发段允许估计构型，留段只读取冻结构型。每组相机只使用自身当次暗峰。',
            '留机对照包括直接三角测量和刚体投影。单机独立分配身份后才与其余相机的预测相减。',
            '匿名对应仅连接同机同段实测峰，外观参数只用开发样本。时间换号不是人工身份真值。',
            '逐段优化同机时间边和整数身份，原始峰全集不变。弱共视帧比较完整实测代价，禁止按平滑程度选解。',
            '几何初始分数、检索证据和收敛状态单列。最终身份变化、分支和不确定性逐项记录。',
            '封存后才可读旧参考。仅在开发段共同有解帧估计常量刚体坐标转换，固定尺度，所有时刻原样对照。',
            '旧版对照保留全段、留段、原无白点和原轮廓组，角差按三维旋转和各轴回绕报告，位置按欧氏距离。',
            '竞争、漏测和不可观测均保留。重获为算法编号上的重获，跨方法冲突不冒充人工错配真值。']))


def verify_spec(root):
    spec = read_config(root/'黑点模型'/'参数与评估规则.json')
    if spec['settings'] != parameters() or spec['version'] != 'v11.1':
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

def coverage_comparison(control, separate, primary):
    """同一组机位、帧、身份按观测最多的模型做比较。没有独立人工真值时保留争议。"""
    models = dict(initial=control, stepwise=separate, primary=primary)
    for a in models.values():
        for name in ('frames','cameras'):
            np.testing.assert_array_equal(a[name],primary[name])
        if a['ids'].shape != primary['ids'].shape:
            raise ValueError('候选模型使用的身份集合不同')
    result = {}
    for key,part in [('all',np.ones(len(FRAMES),bool)), ('development',~holdout(FRAMES)),
                     ('holdout',holdout(FRAMES))]:
        result[key] = {}
        for mode in ('observed','undisputed'):
            valid = {n:((v['ids']>=0)&part[:,None,None]) for n,v in models.items()}
            if mode=='undisputed':
                for n,v in models.items():
                    valid[n] &= ~v['ambiguous']
            amounts = {n:int(v.sum()) for n,v in valid.items()}
            best = max(amounts.values())
            tied = [n for n,v in amounts.items() if v==best]
            common = {}
            for n in tied:
                same = valid[n] & valid['primary']
                common[n] = dict(identity=int(same.sum()),retention=same.sum()/best if best else None,
                                 same_pixel=int(((models[n]['ids']==primary['ids']) & same).sum()))
            result[key][mode] = dict(counts=amounts,best=best,winners=tied,
                   ratio=amounts['primary']/best if best else None, common=common)
    return result


def estimate(root, opt, view):
    """只读冻结结果，各相机组在给定的可见观测范围内独立求解。"""
    started = perf_counter()
    verify_spec(root)
    bind(root/'投影库')
    out = root/'分组测量'/view
    out.mkdir(parents=True)
    pool = Pool(root/'原图'/'static',mode='full')
    bank = atlas(root)
    frozen = load(root/'黑点模型'/'构型.npz')
    choices = group(view)
    raw = compute(pool, frozen, bank, choices, TARGET, opt['workers'])
    archive(out/'几何初解.npz', **raw)
    links = root/'单机时间对应'
    if view == 'main':
        connect(pool, frozen['P'], choices, links, root/'黑点模型'/'时间模型', opt['workers'])
    chain = read_edges(links, choices)
    revised, identity = reassign(pool, raw, chain, frozen['sparse'], TARGET)
    report(out/'身份联合.json', identity)
    result, branches = refine_branches(pool, revised, workers=opt['workers'])
    report(out/'独立分支.json', branches)
    link_seconds = sum(read_config(links/f'连接{k}.json')['seconds'] for k in choices)
    timing = dict(geometry_s=raw['wall_seconds'], temporal_features_s=link_seconds,
                  assignment_s=identity['elapsed_s'], branches_s=branches['seconds'])
    result['wall_seconds'] = sum(timing.values())
    archive(out/'逐帧观测.npz', **result)
    summary = score(result)
    if view == 'main':
        stats, rows = evaluate_disputes(pool, result, chain)
        write_disputes(out,stats,rows)
        report(out/'指派前后.json',dict(before=score(raw),after=summary,overlap=differences(raw,result)))
    if view == 'main':
        prior = load(root/'黑点模型'/'开发对照.npz')
        seed = load(root/'开发建图'/'新构型.npz')
        held = Pool(root/'原图'/'static',mode='holdout')
        baseline_held = compute(held, seed, bank, choices, CONTROL, opt['workers'])
        control = interleave(prior, baseline_held)
        check(pool, control)
        archive(out/'全段对照.npz', **control)
        if opt.get('reference_camera') is None:
            step = load(root/'黑点模型'/'分步构型.npz')
            separate = compute(pool, step, bank, choices, TARGET, opt['workers'])
        else:
            # 外部相机固定时，前述分步构型就是主模型的几何初解。
            separate = raw
        archive(out/'分步对照.npz',**separate)
        report(out/'同身份比较.json', dict(control=score(control), primary=summary,
             separate=score(separate), overlap=differences(control,result),
             against_separate=differences(separate,result),
             by_count=coverage_comparison(control,separate,result)))
    report(out/'本组统计.json', dict(group=view, camera_names=[CAMERAS[i] for i in choices],
           performance=summary, inference_wall_s=result['wall_seconds'], stages=timing,
           features_reused=view!='main', total_seconds=perf_counter()-started,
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
    source = out/'全段世界坐标.npz'
    fixed = release(main, basis, source)
    coverage = review(pool, fixed, out/'身份审核')
    geometry = condition_table(fixed, out/'逐帧几何条件.csv')
    report(out/'几何统计.json',geometry)
    identities = summarize(fixed,out)
    metric = '基线定尺，单位为米' if spec['camera_mode']=='独立基座加开发黑点' else '沿用输入的米制机位'
    export(source, out/'逐点回放', scope='frozen', definition=str(basis['definition']), unit='m',
           metric=metric, timebase=TIMEBASE, input_root=opt['input'])
    report(out/'相机与坐标.json', dict(version='v11.1', names=CAMERAS, T=fixed['T'],P=fixed['P'],
           convention='世界到相机，图像原点为左上角像素中心，横向向右，纵向向下，从 0 计数。',
           parameters='fx fy cx cy k1 k2 p1 p2 k3', basis=basis, clock_hz=TIMEBASE,
           rotation='右手主动旋转，机体代理轴到世界系。矩阵为 Rz(偏航) Ry(俯仰) Rx(横滚)。'))
    count = read_config(root/'原图'/'static'/'pipeline_complete.json')
    acquisition = read_config(root/'原图'/'input.json')
    if not (count['images'] == len(CAMERAS)*len(FRAMES) == acquisition['images']):
        raise ValueError('原图数量与最终报告不一致')
    report(root/'封存.json', dict(version='v11.1', sealed=stamp(), protocol=spec, result=out,
           coverage=coverage, input_root=opt['input'], input_bytes=acquisition['bytes'],
           images=count['images'], detection_s=count['detection_seconds'], comparison_s=count['comparison_seconds'],
           geometry=geometry, identities=identities, tracking_s=main['wall_seconds'], evaluation_export_s=perf_counter()-started,
           primary='分组测量/main/逐帧观测.npz', control='分组测量/main/全段对照.npz',
           conditions=['独立原始标定给出米制尺度，基线稳定为假设。', '机体轴由黑点确定，未使用重心、机头或轮廓。',
           '留机时开发构型与静态标定共享，图像观测和逐帧求解不共享。留段相机和身份构型均未重估。',
           '无人工全帧身份真值。未解、局部秩、重识别、身份分歧和所有残差均保留。']))
