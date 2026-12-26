"""逐项核对身份连续性、重识别以及缺测。身份来自模型，不能据此推断真实切换率。"""
import numpy as np
from scipy.spatial.transform import Rotation
from black_data import CAMERAS, FRAMES, blocks, holdout, archive, report
from black_group import check, score
from black_replay import diagnostics
from verify_geometry import distribution


def tracks(frames, visible):
    """同一时段内记录每个身份两次原图测量之间缺了几帧，边界不延续。"""
    if visible.dtype != bool or len(visible) != len(frames):
        raise ValueError('轨迹可见性必须逐帧给出')
    delta = np.full(visible.shape, -1, np.int32)
    for block in blocks(frames):
        ix = np.searchsorted(frames, block)
        if not len(ix):
            continue
        last = np.full(visible.shape[1:], -1)
        for t in ix:
            current = visible[t]
            followed = current & (last >= 0)
            delta[t, followed] = frames[t]-last[followed]-1
            last[current] = frames[t]
    return delta


def continuity(visible, delta):
    if not np.all((delta < 0) | visible):
        raise ValueError('缺测时刻不能存在延续')
    return dict(measured=int(visible.sum()), first=int((visible & (delta < 0)).sum()),
                adjacent=int((delta == 0).sum()), recovered=int((delta > 0).sum()),
                absent_frames_before_recovery=distribution(delta[delta > 0]))


def review(pool, result, destination):
    """输出全部跳变量、身份歧义和未解状态，后续只能作诊断。"""
    check(pool, result)
    destination.mkdir(parents=True, exist_ok=False)
    frame, pose = result['frames'], result['pose']
    detected = result['ids'] >= 0
    counts = detected.sum(1)
    by_cam = tracks(frame, detected)
    combined = tracks(frame, counts > 0)
    error = diagnostics(result)
    valid = np.isfinite(pose[:, 0, 0])
    length = np.full(len(frame), np.nan)
    angular = np.full_like(length, np.nan)
    step = ((np.diff(frame) == 1) & ~np.diff(holdout(frame)) & valid[:-1] & valid[1:])
    now = np.where(step)[0]+1
    if len(now):
        length[now] = np.linalg.norm(pose[now,:,3]-pose[now-1,:,3], axis=1)
        rot = pose[now,:,:3]@pose[now-1,:,:3].transpose(0,2,1)
        angular[now] = np.rad2deg(Rotation.from_matrix(rot).magnitude())
    archive(destination/'可见与再识别.npz', frames=frame, observed=detected, jump=by_cam, any_jump=combined,
            distance=length, rotation_deg=angular, simultaneous_cameras=counts, error_px=error,
            uncertain=result['ambiguous'], candidates=result['ids'])
    summary = score(result)
    for name, select in [('all', np.ones(len(frame), bool)), ('development', ~holdout(frame)),
                         ('holdout', holdout(frame))]:
        if not select.any():
            continue
        a = summary[name]
        a['identity'] = continuity(counts[select] > 0, combined[select])
        a['per_camera'] = {cam:continuity(detected[select, k], by_cam[select, k])
                           for k, cam in enumerate(CAMERAS)}
        a['disputed_observed'] = int((detected[select] & result['ambiguous'][select]).sum())
        a['undetermined'] = frame[select & ~valid]
        a['step_distance'] = distribution(length[select & np.isfinite(length)])
        a['step_degrees'] = distribution(angular[select & np.isfinite(angular)])
        a['direct_or_single'] = {}
        for n in range(1, len(CAMERAS)+1):
            mask = detected & select[:, None, None] & (counts[:, None, :] == n)
            a['direct_or_single'][str(n)] = distribution(error[mask], pixels=True)
    summary['interpretation'] = ('同一编号消失后重获是算法上的再识别，未引入人工身份真值。'
                                 '无解帧和缺测按原记录保留。位置步长和转角不跨时段，不作筛选。')
    report(destination/'身份与覆盖.json', summary)
    return summary
