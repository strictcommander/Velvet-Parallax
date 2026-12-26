"""逐帧记录局部位姿约束。假定像素坐标独立且标准差为 1 px，不代表真实姿态精度。"""
from pathlib import Path
import numpy as np
from black_data import holdout
from calib_observable import information, values
from calib_optics import camera_frame
from calib_scene import write_table
from rigid_bundle import ensure_rotation
from verify_geometry import distribution


def condition_table(result, out):
    """输入逐帧原始对应表，输出全时段 CSV 和可序列化摘要。未解或秩不足时不填标准差。"""
    frames, T, P, body, pose, ids, obs, reason = (
        np.asarray(result[k]) for k in ('frames', 'T', 'P', 'body', 'pose', 'ids', 'obs', 'reason'))
    camera_frame(T, P)
    n = frames.size
    if (frames.shape != (n,) or not n or frames.dtype.kind not in 'iu' or np.any(frames[1:] <= frames[:-1])
            or body.ndim != 2 or body.shape[1] != 3 or not len(body) or not np.isfinite(body).all()
            or ids.shape != (n, len(T), len(body)) or ids.dtype.kind != 'i' or np.any(ids < -1)
            or obs.shape != ids.shape+(2,) or pose.shape != (n, 3, 4) or reason.shape != (n,)):
        raise ValueError('帧号、构型或逐帧对应表无效')
    seen = ids >= 0
    solved = np.isfinite(pose).all((1, 2))
    if (not np.isfinite(obs[seen]).all() or not np.isnan(obs[~seen]).all()
            or not np.isnan(pose[~solved]).all() or not np.array_equal(solved, seen.any((1, 2)))):
        raise ValueError('点号、像素缺测和位姿状态不一致')
    ensure_rotation(pose[solved, :, :3])
    origin = body.mean(0)
    angles = np.full(n, np.nan)
    distances = np.full(n, np.nan)
    rows = []
    for i, f in enumerate(frames):
        c, k = np.nonzero(seen[i])
        count = seen[i].sum(0)
        start = [int(f), int(holdout(f)), int(solved[i]), reason[i], int(seen[i].any(1).sum()),
                 len(c), int((count > 0).sum()), int((count >= 2).sum())]
        if not solved[i]:
            rows.append(start+['未解', 0]+[None]*6)
            continue
        # 协方差围绕完整冻结构型的均值计算，不因可见身份改变而移动参考点。
        _, J, depth = values(body, c, k, T, P, pose[i], origin)
        if not np.isfinite(J).all() or not (depth > 0).all():
            raise ValueError(f'第 {f} 帧实测对应的投影或深度无效')
        rank, angle, distance, axis = information(J)
        if rank < 6:
            rows.append(start+['秩不足', rank]+[None]*6)
            continue
        # 与位姿导出的条件数采用同一尺度。只计算有实测的身份，每个身份计一次。
        visible = body[count > 0]
        center = visible.mean(0)
        radius = np.sqrt(np.mean(np.sum((visible-center)**2, axis=1)))
        _, normalized, _ = values(body, c, k, T, P, pose[i], center)
        normalized[..., 3:] *= radius
        condition = np.linalg.cond(normalized.reshape(-1, 6))
        if not np.isfinite([condition, angle, distance, *axis]).all():
            raise ArithmeticError(f'第 {f} 帧局部协方差计算异常')
        angles[i], distances[i] = angle, distance
        rows.append(start+['局部满秩', rank, condition, angle, distance, *axis])
    header = ('帧号,留出,有解,原始状态,有测量机位数,实测数,实测身份数,多机实测身份数,几何状态,秩,'
              '姿态条件数,假设1px最弱角标准差_deg,假设1px质心最弱标准差_mm,弱旋转轴X,弱旋转轴Y,弱旋转轴Z')
    write_table(Path(out), header, rows)
    return dict(frames=n, solved=int(solved.sum()), missing=int((~solved).sum()),
                rank_deficient=int((solved & np.isnan(angles)).sum()),
                angular_std_deg=distribution(angles), centroid_std_mm=distribution(distances),
                interpretation='固定标定、构型和身份，假设每个像素坐标独立且标准差为 1 px。'
                '标准差来自六自由度联合协方差，质心为全构型黑点等权中心。'
                '最弱旋转轴按输入世界系表示，正负等价。条件数按可见身份均方根半径归一。'
                '这些量只反映局部几何约束，不能证明解唯一或代表真实精度。全部时刻保留，未按阈值筛选。')
