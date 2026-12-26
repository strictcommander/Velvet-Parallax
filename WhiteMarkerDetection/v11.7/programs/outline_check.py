"""在开发段预先隔离的时间窗中独立求轮廓，保留无解和实测标志。"""
import numpy as np
from geometry import project
from back_pose import errors
from back_geometry import blind_mask
from tracks import FRAMES,validation_frames
from reconstruction import save,summarize,table


def evaluate(folder,solution,markers,observations):
    # 调用前轮廓的候选、双向判据和最终选择均已封存。
    window=blind_mask()&~validation_frames()
    marked=np.isfinite(markers[:,0,0])
    target=solution['target']
    good=solution['valid']
    if np.any(target&~(window&marked)) or np.any(good&~target):
        raise ArithmeticError('遮蔽轮廓试验区间异常')
    labels=np.array(['不在开发对照段','无标记参考姿态','两侧独立初值不足','某个方向未解','边缘支持或秩不足','双向差过大','轮廓条件可比','联合后原图支持或秩不足'])
    state=np.zeros(len(FRAMES),np.int8)
    state[window]=1
    state[window&marked]=2
    state[target]=3
    both=target&np.isfinite(solution['position_difference_mm'])
    state[both]=4
    state[both&solution['measured'].all(0)]=5
    state[good]=6
    state[solution['independent_valid']&~good]=7
    pose=solution['poses']
    distance=np.full((len(FRAMES),2),np.nan)
    for i in np.flatnonzero(good):
        distance[i]=errors(markers[i],pose[i])
    world=(pose[:,:,:3]@solution['body'].T).transpose(0,2,1)+pose[:,None,:,3]
    uv,depth=project(world,solution['T'],solution['P'])
    support=good[:,None,None]&np.isfinite(observations[...,0])
    if np.any(depth.transpose(0,2,1)[support]<=0):
        raise ArithmeticError('轮廓验证点落在相机后方')
    delta=uv.transpose(0,2,1,3)-observations
    residual=np.linalg.norm(delta,axis=-1)
    if not np.array_equal(np.isfinite(residual),support):
        raise ArithmeticError('轮廓验证像点数量不一致')
    with (folder/'analysis.npz').open('xb')as fp:
        np.savez(fp,**solution,state=state,state_labels=labels,position_delta_mm=distance[:,0],
                 angle_delta_deg=distance[:,1],residual_px=residual,residual_xy=delta)
    with np.load(folder/'direct.npz')as rec:
        timing={k:float(rec[k])for k in ('seconds','worker_seconds','combined_seconds')}
    table(folder/'开发遮蔽检查.csv',['帧号','核对状态','位置差_mm','姿态角差_deg','实测标记数','已对照标记数'],
          ([int(FRAMES[i]),str(labels[state[i]]),
            *(distance[i].tolist()if good[i]else['','']),
            int(np.isfinite(observations[i,...,0]).sum()),int(support[i].sum())]for i in np.flatnonzero(window)))
    metrics=dict(total=int(window.sum()),reference=int((window&marked).sum()),target=int(target.sum()),compared=int(good.sum()),
                 before_motion=int(solution['independent_valid'].sum()),time_supported=int(solution['time_prior'].sum()),
                 states={str(labels[k]):int((state==k).sum())for k in range(1,len(labels))},
                 position_mm=summarize(distance[:,0]),angle_deg=summarize(distance[:,1]),
                 marker_error_px=summarize(residual),timing=timing,
                 note='相机和四标记模板按本轮开发段确定。轮廓形状拟合、边界初值、运动二阶矩和联合求解均未使用对照窗的标记姿态或坐标。轮廓和标记姿态的差值不是实物真值。')
    save(folder/'summary.json',metrics)
    print('条件轮廓对照',metrics['compared'],'/',metrics['total'],metrics['marker_error_px'],flush=True)
