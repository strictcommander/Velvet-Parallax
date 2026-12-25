"""v8.11_逐帧对称中心。先用当前及此前的原始测量认定身份，再从当前图像求对称中心和白点位姿。"""
from pathlib import Path
from contextlib import nullcontext
from time import perf_counter
import sys
import numpy as np
from tracks import FRAMES, CAMS, MARKS, LAB, ROOT, legacy, validation_frames
from recording import Session, now, save, table, ticks
from causal import Forward
from body import centers, estimate
from differential import analytic_pose
from low_latency import check_stream, peak_pool, io_report
import spot_optics

VERSION = 'v8.11_逐帧对称中心'


def paired_center(task, *, reader=spot_optics.window):
    frame, c, k, edge = task
    start, t0 = now(), perf_counter()
    image, origin = reader(CAMS[c], frame, *edge[1:3])
    t1 = perf_counter()
    point, quality = spot_optics.fit(image, edge[1:3]-origin, edge[3:5], edge[5])
    return (frame, c, k, point+origin, quality, start, now(), t1-t0, perf_counter()-t1)


class OpticalHistory(Forward):
    def __init__(self, X, T, P, gate, pool, *, overlap=None):
        super().__init__(X, T, P, gate)
        self.pool = pool
        self.overlap = overlap
        self.stamps, self.relative = ticks()
        self.original = np.full((len(FRAMES), 4, 4, 2), np.nan)
        self.prior_pose = np.full((len(FRAMES), 3, 4), np.nan)
        self.rows, self.phases = [], []

    def feed(self, frame, points, initial, A, S):
        # 身份链仅保留原始边缘观测。新测中心由当前图像给出，不反馈给下一帧。
        i = self.groups
        raw, pose, sensitivity = super().feed(frame, points, initial, A, S)
        self.original[i] = raw
        self.prior_pose[i] = pose
        started, t0 = now(), perf_counter()
        tasks = []
        for c, k in np.argwhere(np.isfinite(raw[...,0])):
            edge, = points[c][np.all(points[c][:,1:3] == raw[c,k], axis=1)]
            tasks.append((frame, int(c), int(k), edge))
        measured = np.full_like(raw, np.nan)
        results = (self.pool.map(paired_center, tasks) if self.overlap is None
                   else self.overlap.collect(tasks, points))
        for task, result in zip(tasks, results, strict=True):
            f, c, k, uv, quality, a, b, read, elapsed = result
            if (f,c,k) != task[:3] or not np.isfinite(uv).all():
                raise ArithmeticError('原图测量顺序或输出异常')
            measured[c,k] = uv
            self.rows.append([frame, CAMS[c], MARKS[k], self.stamps[i,c], self.relative[i,c],
                              *task[3], *uv, *quality, a, b, read, elapsed])
        t1 = perf_counter()
        if not np.array_equal(np.isfinite(raw),np.isfinite(measured)):
            raise ArithmeticError('原图量测前后身份集合不一致')
        solved = np.isfinite(pose).all()
        if solved:
            # 仅用这一帧的对称中心重算位姿，不沿用旧位姿作为输出。
            fit = analytic_pose(self.X,measured,self.T,self.P,pose)
            if fit is None:
                raise ArithmeticError(f'第 {frame} 帧姿态无法求解')
            pose, errors, sensitivity = fit
            seen = np.isfinite(measured[...,0]).any(1)
            front = (centers(self.T)[seen]-pose[:,3]) @ pose[:,2] < 0
            if not np.isfinite(errors).all() or errors.max() > self.gate or not front.all():
                raise ArithmeticError(f'第 {frame} 帧白点姿态未通过几何检查')
        elif not (np.isnan(pose).all() and np.isnan(sensitivity).all()):
            raise ArithmeticError('姿态分量不完整')
        t2 = perf_counter()
        self.phases.append([frame, started, now(), len(tasks), int(solved), t1-t0, t2-t1])
        return measured, pose, sensitivity

    def write(self, log):
        np.savez(log.out/'identity_source.npz', obs=self.original, poses=self.prior_pose)
        table(log.art/'对称中心.csv',
              '帧号,相机,身份,采集时间戳,相对秒,热峰,原始x,原始y,短轴,长轴,短轴角度,梯度轮廓RMS,对比度,对称x,对称y,像元对数,噪声,迭代数,平均代价,对称灰度差RMS,开始北京时间,完成北京时间,读取秒,估计秒'.split(','),
              self.rows)
        label = '读图与对称中心秒' if self.overlap is None else '确定身份后等待对称中心秒'
        table(log.art/'逐帧对称中心计时.csv',
              f'帧号,开始北京时间,结束北京时间,有身份点数,有白点姿态,{label},姿态重算秒'.split(','), self.phases)


def replay(calibration, processes=10, *, overlap=None):
    from live import replay_ordered, infer, detect, torch, verify_sources, score
    from deliver import export, verify
    version = VERSION if overlap is None else overlap.version
    with Session(version, '原速逐帧回放', len(CAMS)*len(FRAMES)) as log:
        with log.stage('load'):
            with np.load(calibration) as params:
                T, P = params['T'], params['P']
            X = estimate(T,P,legacy(),validation_frames())
            model = infer(LAB/'work'/'v8_HeatmapCNN')
            detect(model, np.zeros((4,750,1024),np.uint8))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            save(log.out/'configuration.json',dict(version=version, model='v8_HeatmapCNN',
                 calibration=str(Path(calibration).resolve().relative_to(ROOT)),
                 identities=MARKS, cameras=CAMS, processes=processes, timestamp_hz=10**9,
                 causal=True, gate_px=14., identity_source='v8.9', measurement=spot_optics.VERSION,
                 solver='analytic_pose', source_data='measurements.jsonl 与 identity_source.npz 仅用于追溯身份',
                 extra_processes=0 if overlap is None else overlap.workers,
                 timing='端到端包含所有已选点的测量和重新解算姿态。分阶段中并行测量的重叠部分不重复累加。'))
            np.savez(log.out/'frozen.npz',body=X,T=T,P=P)
        start = io_report()
        notify = None if overlap is None else overlap.submit
        with (nullcontext() if overlap is None else overlap), peak_pool(
                X,T,P,14.,processes,True,with_pool=True,on_edge=notify) as (send,pool), log.stage('recognition'):
            history = OpticalHistory(X,T,P,14.,pool,overlap=overlap)
            y,A,S = replay_ordered(log,model,X,T,P,send,True,history=history)
        finish = io_report()
        save(log.out/'disk_io.json', {k:finish[k]-start[k] for k in finish})
        with log.stage('export'):
            history.write(log)
            if overlap is not None:
                overlap.audit(log,len(history.rows))
            export(log,y,A,S,X,T,P,coordinate_source='heatmap_symmetric_intensity')
            log.update(export_complete=True)
        with log.stage('verification'):
            verify(log,y,A)
            verify_sources(log.out,history.original)
            spot_optics.verify(log,y)
            check_stream(log.art/'在线输出.jsonl',y,A)
            save(log.out/'quality.json',score(y))
    return log.out


if __name__ == '__main__':
    replay(sys.argv[1], int(sys.argv[2]))
