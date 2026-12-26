"""v11 黑点重建评估。输入必须来自本轮独立黑点求解，只统计已有结果，不更新模型。"""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import argparse
import numpy as np
from verify_clock import BASE, CAMERAS, FRAMES, TZ, now, save, split, table, usage
from verify_geometry import evaluate

WORK = BASE/'flightlab'/'work'/'black11'


def comparison(counts):
    """调用者应先确认各版本使用同一数据、物理身份和可见性统计标准。"""
    if not counts or any(type(v) is not int or v<0 for v in counts.values()):
        raise ValueError('需要非负整数的同口径有效点数')
    best = max(counts.values())
    required = (95*best+99)//100
    return {k:dict(observed=n,best=best,minimum=required,ratio=n/best if best else None,
                   retained=n>=required if best else None) for k,n in counts.items()}


def read_input(path, scope):
    src = path.resolve(strict=True)
    if not src.is_relative_to(WORK) or src.suffix!='.npz':
        raise ValueError('仅接收本轮 black11 工作区中的显式 NPZ 文件')
    with np.load(src,allow_pickle=False) as archive:
        frames = archive['frames']
        if frames.ndim!=1 or not len(frames) or frames.dtype.kind not in 'iu':
            raise ValueError('需提供原始帧号')
        if scope=='development' and any(split(int(f))[1]=='holdout' for f in frames):
            raise ValueError('开发评估不能读取外层留出段的观测或姿态')
        return dict(frames=frames, **{k:archive[k] for k in ('T','P','body','pose','obs')})


def continuity(frames, visibility):
    """同一标签的连续出现不能证明物理身份正确。只记可观测事件，不推定身份切换。"""
    labels = np.zeros(visibility.shape,dtype=np.int8)
    seen = np.zeros(visibility.shape[1:],bool)
    last = np.zeros_like(seen)
    section = np.zeros(len(frames),int)
    segment = -1
    for i,f in enumerate(frames):
        if i==0 or f!=frames[i-1]+1 or split(f)[1]!=split(frames[i-1])[1]:
            segment += 1
            seen.fill(False)
            last.fill(False)
        section[i] = segment
        present = visibility[i]
        labels[i,present&~seen] = 1
        labels[i,present&last] = 2
        labels[i,present&seen&~last] = 3
        seen |= present
        last[:] = present
    if not np.array_equal(labels>0,visibility):
        raise ArithmeticError('连续性记录与可见性不符')
    return section,labels


def write_result(folder, data, report):
    frames,obs = data['frames'],data['obs']
    if obs.shape[1] != len(CAMERAS):
        raise ValueError('相机数量与配置不符，请核对 FLIGHTLAB_CAMERAS_JSON 顺序')
    measured = np.isfinite(obs[...,0])
    any_cam = measured.any(1)
    section,events = continuity(frames,any_cam)
    _,cam_events = continuity(frames,measured)
    direct,held,pose = report['direct'],report['held'],report['poses']
    states = {'missing_pose':'未报告位姿','no_reference':'无已知结构点',
              'incomplete_template':'结构点不全','insufficient_identities':'已知身份不足三点',
              'collinear_body':'结构点共线','behind_camera':'存在负深度',
              'locally_observable':'局部满秩','pose_rank_deficient':'局部秩亏'}
    def counts(a):
        return [int((a==k).sum()) for k in (1,2,3)]
    def errors(values):
        visible = values[np.isfinite(values)]
        if not len(visible):
            return [0,0,'','']
        return [len(visible),int((visible>1).sum()),float(np.percentile(visible,95)),float(visible.max())]
    rows,logs,missing = [],[],[]
    for i,f in enumerate(frames):
        value = pose['condition'][i]
        block,role = split(f)
        if not pose['emitted'][i]:
            count = int(any_cam[i].sum())
            if count==0:
                reason = '没有已关联的黑点'
            elif count<3:
                reason = '实测身份少于三点'
            elif not np.isfinite(data['body'][any_cam[i]]).all():
                reason = '观测对应的机体模型不全'
            elif pose['body_rank'][i]<2:
                reason = '已知结构点共线'
            else:
                reason = '未输出位姿，六个输入数组不含求解器具体失败原因'
            missing.append([f,role,count,reason])
        rows.append([f,block,role,section[i],int(measured[i].sum()),int(any_cam[i].sum()),
                     *counts(events[i]),*counts(cam_events[i]),int((direct['views'][i]>=2).sum()),
                     int((direct['status'][i]=='ok').sum()),pose['direct_rank'][i],pose['body_rank'][i],
                     int(pose['emitted'][i]),states[pose['status'][i]],'' if pose['rank'][i]<0 else pose['rank'][i],
                     '' if np.isnan(value) else value,*errors(direct['error_px'][i]),
                     int(held['eligible'][i].sum()),*errors(held['error_px'][i]),*errors(pose['error_px'][i])])
        logs.append([f,now(),i+1])
    fields=('帧号,段号,用途,独立序列,实测数,身份数,首次出现,连续出现,间断再现,各机首次出现,各机连续出现,各机间断再现,'
            '可尝试交会,已交会,三维点仿射秩,结构点仿射秩,有位姿,姿态核查,位姿导数秩,无量纲条件数,'
            '重投影数,重投影超1,重投影P95_px,重投影最大_px,固定对应留机应测数,固定对应留机实测数,固定对应留机超1,'
            '固定对应留机P95_px,固定对应留机最大_px,位姿投影数,位姿投影超1,位姿投影P95_px,位姿投影最大_px')
    table(folder/'逐帧可观测性.csv',fields.split(','),rows)
    table(folder/'progress.csv',['frame','reported_at_beijing','reported_frames'],logs)
    table(folder/'未解位姿.csv',['帧号','用途','身份数','可核对的情况'],missing)
    diagnostics = []
    for source,arr in [('所有身份的交会',direct['status']),('固定对应的几何留机',held['status']),('位姿',pose['status'])]:
        for key,count in zip(*np.unique(arr,return_counts=True),strict=True):
            diagnostics.append([source,key,int(count)])
    table(folder/'全部状态计数.csv',['项目','状态代码','数量'],diagnostics)
    out = dict(frames=frames,sequence=section,identity_events=events,camera_events=cam_events)
    for group in ('direct','held','poses','distances'):
        out.update({group+'_'+k:v for k,v in report[group].items()})
    with (folder/'details.npz').open('xb') as stream:
        np.savez_compressed(stream,**out)
    report['summary']['cameras'] = list(CAMERAS)
    report['summary']['continuity'] = dict(first_continuous_reappeared=counts(events),
        per_camera={c:counts(cam_events[:,i]) for i,c in enumerate(CAMERAS)},
        identity_switches=None, verified_reidentifications=None,
        note='代码 0 无观测，1 本序列首次出现，2 连续出现，3 间断再现。只描述标签连续性。无独立身份真值。')
    report['summary']['interpretation'] = dict(
        method='固定对应下的交会、原像素残差与去掉一机后的预测',
        strict_camera_holdout=None,
        camera_note='关联已使用所有机位的测量。严格留一机须从其他机位重新独立求解并独立测定被留机位身份。',
        pose_axes='机体系由独立黑点结构定义，不能据此声称物理机头方向或绝对世界尺度。',
        missing_positions=int((~measured).sum()),missing_poses=len(missing),
        detector_rejection_reasons=None,
        mask_note='NaN 表示该位置没有有效输入。无独立可见性和求解日志时不将其推断成检测失败或遮挡。',
        causes={'insufficient_views':'少于两机','inverse_distortion':'畸变反解失败或不可逆',
                'coincident_centers':'光心重合','ray_rank_deficient':'交会射线秩亏','behind_camera':'非正深度',
                'pixel_rank_deficient':'像素投影导数秩亏','no_descent':'未取得充分下降',
                'not_converged':'迭代未收敛','no_measurement':'被留机无实测点',
                'behind_held_camera':'被留机深度非正','ok':'有解'},pose_codes=states)
    save(folder/'metrics.json',report['summary'])
    with np.load(folder/'details.npz',allow_pickle=False) as archive:
        for k,v in out.items():
            np.testing.assert_array_equal(archive[k],v)
    return len(out)


def run(path,scope):
    if scope not in ('development','frozen'):
        raise ValueError('用途必须是 development 或 frozen')
    mark = datetime.now(TZ)
    begin = perf_counter()
    folder = WORK/'speed'/mark.strftime('v11_黑点几何核验_%Y%m%d_%H%M%S_%f')
    folder.mkdir()
    print(folder,flush=True)
    log = dict(started=mark.isoformat(),scope=scope,source=str(path),evaluation_only=True,
               note='计时仅为评估耗时，不包含检测、跟踪或三维重建。输入来源和冻结状态需由调用方独立核实。')
    try:
        before = usage()
        t0 = perf_counter()
        data = read_input(path,scope)
        t1 = perf_counter()
        after = usage()
        required = [f for f in FRAMES if scope=='frozen' or split(f)[1]=='development']
        log.update(read_seconds=t1-t0,io_delta={k:after[k]-before[k] for k in after},
                   expected_groups=len(required),supplied_groups=len(data['frames']),
                   first=int(data['frames'][0]),last=int(data['frames'][-1]))
        log['not_supplied_frames'] = sorted(set(required)-set(data['frames'].tolist()))
        computed = evaluate(**data)
        emitted = int(computed['poses']['emitted'].sum())
        computed['summary']['eligibility'] = dict(expected=len(required),supplied=len(data['frames']),
            not_supplied=log['not_supplied_frames'],emitted=emitted,pose_fraction_of_expected=emitted/len(required),
            scope=scope,note='缺少整帧时按应测时段计覆盖，几何误差仅用已有输入，不补造观测。')
        t2 = perf_counter()
        log['geometry_seconds'] = t2-t1
        log['arrays_confirmed'] = write_result(folder,data,computed)
        log['export_and_verify_seconds'] = perf_counter()-t2
        log['completed'] = True
    except BaseException as exc:
        log.update(completed=False,error=str(exc))
        raise
    finally:
        log.update(finished=now(),total_seconds=perf_counter()-begin)
        save(folder/'status.json',log)
    return folder


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--scope',choices=('development','frozen'),default='development')
    args = parser.parse_args()
    run(args.source,args.scope)
