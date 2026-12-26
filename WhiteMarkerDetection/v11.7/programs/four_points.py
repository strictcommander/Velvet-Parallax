"""从唯一一轮原图候选出发，先独立标定，再重建、复核和导出。"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter
import numpy as np
from tracks import AIR, FOUR, FRAMES, validation_frames
from reconstruction import export, save, table, now
from recording import addline
from candidates import prepare_reader, initialize_worker, extract, initialize
from body import angles
from joint import joint_calibration,compare_direct
from matcher import Photometry, assignment, fit_poses, strict_check


def calibrate(out,frames,points,pool,calib,held,timing):
    # 初始构型、相邻速度上限、定名及形变参数都由本折开发时段实测点得到。
    all_views=set(range(len(AIR)))
    T0,P0=calib.compact()
    X0,limit=initialize(out,frames,T0,P0,points,held)
    train,_,rough=assignment(pool,points,X0,T0,P0,limit,~held,all_views,held)
    photo=Photometry(points)
    measured=photo.refine(pool,train)
    save(out/'development.json',rough)
    timing('开发身份与原图中心')
    adjusted,X=joint_calibration(out,calib,measured,held,pool)
    T,P=adjusted.compact()
    timing('场地与开发联合标定')
    from shape_replay import development
    development(out,pool,points,photo,X,T,P,limit,held)
    timing('固定相机后开发段重定名与封存')
    return adjusted,X,T,P,photo,limit


def replay(plan,job,out,frames,calib,stamps):
    if not np.array_equal(FRAMES,frames):
        raise ValueError('要求完整同步时段')
    timing_rows=[]
    start=perf_counter()
    def timing(name):
        nonlocal start
        t=perf_counter()
        row=dict(stage=name,seconds=t-start,at=now())
        timing_rows.append(row)
        addline(out/'stages.jsonl',row)
        print(name,round(t-start,3),'秒',flush=True)
        start=t
    with ProcessPoolExecutor(job['workers'],mp_context=get_context('spawn'),initializer=initialize_worker) as pool:
        points=extract(frames,out,pool,job['workers'])
        timing('单次热图与原图边缘')
        held=validation_frames()
        all_views=set(range(len(AIR)))
        adjusted,X,T,P,photo,limit=calibrate(out,frames,points,pool,calib,held,timing)
        assigned,poses,events=assignment(pool,points,X,T,P,limit,np.ones(len(frames),bool),all_views,held)
        save(out/'paths.json',events)
        with (out/'before_optics.npz').open('xb') as fp:
            np.savez(fp,frames=frames,obs=assigned,poses=poses)
        obs=photo.refine(pool,assigned)
        poses,sens=fit_poses(pool,X,obs,T,P,poses)
        timing('固定标定后的全段逐点关联与位姿')
        stats=finalize(plan,out,frames,adjusted,stamps,X,T,P,obs,poses,sens,pool,timing)
        print('本轮正式重建',stats,flush=True)
        proof=strict_check(out,pool,points,photo,X,T,P,limit,held)
        print('独立留机',proof['score'],flush=True)
        timing('独立留机重新定名')
        from shape_export import solve as shape_review
        shape_review(out,X,T,P,held,pool,out/'marker_poses.npz')
        timing('附加形状估计与独立留机')
    timing('结束并行计算')
    save(out/'timing.json',dict(stages=timing_rows,notes='场地初标、启动、隔离和退出另计。完整墙钟见 status.json。'))
    return stats


def finalize(plan,out,frames,calib,stamps,X,T,P,obs,poses,sensitivity,pool,timing):
    stats = export(out, calib, list(frames), stamps, FOUR, obs)
    compare_direct(out)
    timing("直接三角测量与导出")
    front = np.isfinite(poses[:, 0, 0])
    current = out / 'marker_poses.npz'
    with current.open('xb') as fp:
        np.savez(fp, frames=list(frames), T=T, P=P, obs=obs, body=X, poses=poses, sensitivity=sensitivity)
    from outlines import solve
    poses, edges, temporal = solve(plan.name, out, current, T, P, X, poses, obs, pool)
    if np.any(temporal & ~edges):
        raise ArithmeticError('非轮廓姿态不得标成运动联合测量')
    held = validation_frames()
    rows = []
    for i, f in enumerate(frames):
        if not (front[i] or edges[i]):
            rows.append([f, '未解', *[''] * 6])
            continue
        rows.append([f, '标记点' if front[i] else '轮廓', *poses[i, :, 3], *angles(poses[i])])
    table(out / '飞机姿态.csv', ['帧号', '来源', 'X_m', 'Y_m', 'Z_m', '横滚角_deg', '俯仰角_deg', '偏航角_deg'], rows)
    table(out / '姿态求解来源.csv', ['帧号', '来源', '含时间约束', '留出时段'],
          ([f, rows[i][1], int(temporal[i]), int(held[i])] for i, f in enumerate(frames)))
    with (out / 'poses.npz').open('xb') as fp:
        np.savez(fp, frames=list(frames), poses=poses, marker_pose=front, outline=edges, time_prior=temporal)
    stats.update(marker_pose=int(front.sum()), outline_only=int(edges.sum()), time_constrained=int(temporal.sum()), missing_pose=int((~front & ~edges).sum()))
    from rigid_metrics import audit
    audit(out,X,T,P,obs,poses,front,edges)
    timing('轮廓拟合、姿态与刚体复核')
    save(out / 'summary.json', stats)
    return stats
