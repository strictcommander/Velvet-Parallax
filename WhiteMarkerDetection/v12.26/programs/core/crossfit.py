"""每张原图只做一次独立单机测量。各折从当前开发曝光重新标定、交会和建立连续身份。"""
from time import perf_counter
import json
import numpy as np
from calibration_io import save,now
from field_calibration import scene
from outputs import export
from identity_report import solve_identity
from motion_support import calibration_samples
import radiance


def run_folds(context, source, cameras, frames, ticks, camera, workers, out, solve, analyze, stage, gate):
    start=perf_counter()
    fold=((frames-frames[0])//16)%5
    totals=np.bincount(fold,minlength=5)
    if np.any(totals==0) or np.any(len(frames)-totals<2):
        raise ValueError('每一折都要有检验时段和可用的开发曝光')
    save(out/'fold_plan.json',dict(frames=frames.tolist(),fold=fold.tolist(),held_counts=totals.tolist(),
         selection='按实际首帧连续每 16 帧轮换，按整块隔离，输入单帧测量相互独立'))
    with stage(out,'准备原图提点'):
        engine=radiance.compile_reader(out)
    with stage(out,'独立单帧测量和相邻图光流'):
        data,adj,plate=radiance.scan(source,cameras,camera.size,frames,ticks,None,out,workers,engine)
    counts=np.array([np.bincount([r['camera'] for r in group],minlength=len(cameras)) for group in data])
    if len(adj)!=len(frames) or adj[0]:
        raise ValueError('相邻证据未按后一帧索引')
    results=[]
    tested=np.zeros(len(frames),dtype=np.int64)
    for k in range(5):
        tic=perf_counter()
        held=fold==k
        folder=out/f'fold_{k}'
        folder.mkdir()
        # 只把两端归属相同的相邻帧边交给本折。标定另行切出同一开发块内部的相邻边。
        links=[row if i and held[i]==held[i-1] else [] for i,row in enumerate(adj)]
        with stage(folder,'独立场地标定'):
            initial,lens,landmarks,moving=scene(source,cameras,frames,held,camera,context.landmarks,folder)
        with stage(folder,'本折无名圆与场地联合标定'):
            T,P=solve(frames,held,folder,workers,camera.size,initial,lens,landmarks,moving,
                      calibration_samples(frames,held,data,links))
        with stage(folder,'全段交会和独立留机'):
            stereo,states,geometry=analyze(folder,workers,T,P,frames,held,data)
        with stage(folder,'连续身份和导出'):
            summary=export(folder,frames,cameras,ticks,held,T,P,data,stereo,states,links,counts,plate)
        with stage(folder,'同机互斥和切机身份独立复验'):
            solve_identity(folder,workers,T,P,frames,cameras,ticks,held,data,links,gate,geometry=geometry)
            del geometry
        with (folder/'匿名留机.jsonl').open(encoding='utf8') as fp:
            checked=[json.loads(line)['frame']for line in fp]
        if checked!=frames[held].tolist():
            raise ValueError('留机时段漏记、重复或顺序不符')
        tested+=held
        report=dict(fold=k,held=int(held.sum()),complete=True,seconds=perf_counter()-tic,finished=now())
        save(folder/'status.json',report)
        results.append(dict(**report,summary=summary))
        print('完成留段复验',k,report['held'],round(report['seconds'],3),flush=True)
    if not np.all(tested==1):
        raise ArithmeticError('每个时刻都应且只应接受一次留机验证')
    save(out/'summary.json',dict(frames=len(frames),images=ticks.size,folds=results,
         total_seconds=perf_counter()-start,definition='各折共用本次单图提点和独立图像对的光流，不共享场地解、机位优化、交会或连续身份'))
