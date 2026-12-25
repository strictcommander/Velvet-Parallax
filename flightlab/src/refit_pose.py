"""以对称光度中心重算三维与姿态。保留原标定、身份、机体模板及独立轮廓测量。"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from build_view import getj
from coverage_report import score
from deliver import export, verify
from merge_pose import check_rigid, copy_ref
from recording import Session, now, save, table
from temporal import solve_observations
from tracks import CAMS, FRAMES, LAB, MARKS, ROOT, timing, validation_frames


def completed(folder, version):
    src = folder.resolve(strict=True)
    if not src.is_relative_to(LAB):
        raise ValueError('路径超出项目')
    run = getj(src / 'pipeline_complete.json')
    cfg = getj(src / 'configuration.json')
    if not run['completed'] or run['version'] != version or cfg['version'] != version:
        raise ValueError('版本或完成状态不符')
    if cfg['cameras'] != CAMS or cfg['identities'] != MARKS:
        raise ValueError('身份或机位顺序不符')
    return src, cfg


def stats(x):
    a = np.asarray(x)
    if not a.size or not np.isfinite(a).all():
        raise ValueError('无有效的成组差值')
    return dict(n=int(a.size), median=float(np.median(a)), p95=float(np.percentile(a, 95)),
                maximum=float(a.max()), rms=float(np.mean(a*a)**.5))


def solve(log, base, measured):
    with log.stage('输入'):
        src, cfg = completed(base, 'v10.1')
        mark, params = completed(measured, 'v8.10_对称中心')
        tracking = (LAB / params['source']).resolve(strict=True)
        if tracking != LAB / 'v8.4' / 'results' / cfg['tracker']:
            raise ValueError('标定与检测版本的来源不同')
        with np.load(src / 'association.npz') as prev, np.load(mark / 'association.npz') as new:
            for name in ('body', 'T', 'P'):
                np.testing.assert_array_equal(prev[name], new[name])
            B, T, P, y = (new[k] for k in ('body', 'T', 'P', 'obs'))
            old, x, edges, front = (prev[k] for k in ('poses', 'obs', 'outline', 'marker_pose'))
            np.testing.assert_array_equal(np.isfinite(x), np.isfinite(y))
            np.testing.assert_array_equal(front, ~edges)
            if np.isinf(y).any() or np.isinf(x).any():
                raise ValueError('无穷坐标')
            with np.load(tracking / 'association.npz') as first:
                np.testing.assert_array_equal(x, first['obs'])
        original = getj(src / 'recognition_complete.json')
        extra = getj(mark / 'recognition_complete.json')
        if extra['points'] != int(np.isfinite(y[..., 0]).sum()) or extra['failed']:
            raise ValueError('原图测量不完整')
        cfg.update(version=log.version, recognition_version=params['version'], measurement='spot_optics',
                   reference=str(src.relative_to(ROOT)), remeasurement=str(mark.relative_to(ROOT)),
                   note='旧版给出身份和姿态初值。重新测量每个白点的中心，逐帧重算位姿。轮廓姿态保留原解。')
        save(log.out / 'configuration.json', cfg)
    with log.stage('独立逐帧解算'):
        A = np.full_like(old, np.nan)
        A[edges] = old[edges]
        S = np.full((len(A), 6), np.nan)
        rows = []
        elapsed = 0.
        for i, frame in enumerate(FRAMES):
            stamp = now()
            start = perf_counter()
            # 旧位姿仅作数值初值。目标函数只用本帧各台相机的全部有效观测。
            if front[i]:
                sol = solve_observations(B, y[i], T, P, old[i], cfg['gate_px'])
                if sol is None:
                    raise ArithmeticError(f'第 {frame} 帧未满足原姿态几何条件')
                A[i], S[i] = sol
            sec = perf_counter() - start
            elapsed += sec
            rows.append([frame, stamp, now(), sec, int(front[i])])
            if (i+1) % 16 == 0 or i+1 == len(A):
                log.update(completed_images=(i+1)*len(CAMS), frame=int(frame))
        check_rigid(A)
        np.testing.assert_array_equal(A[edges], old[edges])
        table(log.art / '位姿复算耗时.csv', ['帧号','开始北京时间','完成北京时间','求解秒','白点复算'], rows)
        # 分段实测相加，不将多次进程运行包装成一次连续测速。
        sec = original['wall_seconds'] + extra['seconds'] + elapsed
        save(log.out / 'recognition_complete.json', dict(
            recognition_complete=True, wall_seconds=sec, aggregate_images_per_second=len(A)*len(CAMS)/sec,
            previous_tracking_s=original['wall_seconds'], symmetry_s=extra['seconds'], repeat_pose_s=elapsed,
            note='热图识别、对称中心和白点位姿复算分段实测相加，不含另行测量的轮廓、启动和导出。'))
        np.savez(log.out / 'association.npz', obs=y, T=T, P=P, poses=A, body=B, sensitivity=S,
                 marker_pose=front, outline=edges, seconds=sec)
    with log.stage('导出'):
        copy_ref(src / (log.prefix+'_运行时间.csv'), log.out / (log.prefix+'_运行时间.csv'))
        for name in ('模型运行时间.csv', '轮廓姿态证据.csv'):
            copy_ref(src / 'artifacts' / name, log.art / name)
        def data_rows(path):
            with path.open(encoding='utf-8-sig', newline='') as stream:
                return list(csv.reader(stream))
        phases = data_rows(src / 'artifacts' / '分阶段计时.csv')
        add = data_rows(mark / 'artifacts' / '逐帧测量时间.csv')
        for a, b, d in zip(phases[1:], add[1:], rows, strict=True):
            if int(a[0]) != int(b[0]) or int(a[0]) != d[0]:
                raise ValueError('分阶段帧号错位')
            a.extend(b[1:4] + d[1:4])
        phases[0].extend(['对称开始_北京时间','对称完成_北京时间','对称中心_秒','复算开始_北京时间','复算完成_北京时间','位姿复算_秒'])
        table(log.art / '分阶段计时.csv', phases[0], phases[1:])
        export(log, y, A, S, B, T, P, edges, 'heatmap_gray_edge_symmetric_intensity')
        save(log.out / 'quality.json', score(y))
        times = timing()
        quat = Rotation.from_matrix(A[:, :, :3]).as_quat(canonical=True)[:, [3, 0, 1, 2]]
        names = ['帧号','相对时间_秒','来源','X_m','Y_m','Z_m','qw','qx','qy','qz']
        table(log.art / '机体到世界变换.csv', names+[f'R{i+1}{j+1}' for i in range(3) for j in range(3)],
              ([f, times[i], '机翼标记' if front[i] else '机体轮廓', *A[i,:,3], *quat[i], *A[i,:,:3].ravel()]
               for i, f in enumerate(FRAMES)))
        d = (A[:,:,3]-old[:,:,3])*1000.
        length = np.linalg.norm(d, axis=1)
        angle = np.rad2deg(Rotation.from_matrix(A[:,:,:3] @ old[:,:,:3].transpose(0,2,1)).magnitude())
        val = validation_frames()
        table(log.art / '新旧姿态差.csv', ['帧号','留出时段','白点复算','差X_mm','差Y_mm','差Z_mm','位置差_mm','转角差_deg'],
              ([f, int(val[i]), int(front[i]), *d[i], length[i], angle[i]] for i, f in enumerate(FRAMES)))
    with log.stage('逐项核验'):
        verify(log, y, A)
        with np.load(src / 'artifacts/world.npz') as w, np.load(log.art / 'world.npz') as q:
            for k in ('stamp', 't', 'outline'):
                np.testing.assert_array_equal(w[k], q[k])
            for k in ('fitted', 'euler'):
                np.testing.assert_array_equal(w[k][edges], q[k][edges])
            valid = np.isfinite(w['xyz']).all(-1)
            np.testing.assert_array_equal(valid, np.isfinite(q['xyz']).all(-1))
            np.testing.assert_array_equal(np.isfinite(w['reprojection']), np.isfinite(q['reprojection']))
            motion = np.linalg.norm(q['xyz'][valid]-w['xyz'][valid], axis=-1)*1000
            for label, mask in (('白点姿态', front), ('留出白点姿态', front & val)):
                save(log.art / (label+'变化.json'), dict(position_mm=stats(length[mask]), rotation_deg=stats(angle[mask])))
            save(log.art / '三角测量变化.json', stats(motion))
        log.update(export_complete=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('measured', type=Path)
    args = parser.parse_args()
    with Session('v10.2', '对称中心与轮廓分列重建', 4*len(FRAMES)) as log:
        solve(log, args.base, args.measured)
