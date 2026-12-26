"""将白孔直接三角测量、四孔刚体约束及轮廓姿态分列，保留单机和缺测。"""
from itertools import combinations
import numpy as np
from tracks import AIR,FOUR,FRAMES,validation_frames
from reconstruction import save,table,summarize
from geometry import project


def audit(out,body,T,P,obs,poses,markers,outlines):
    with np.load(out/'measurements.npz') as data:
        xyz=data['xyz']
        direct=data['error_px']
        np.testing.assert_allclose(data['obs'],obs,rtol=0.,atol=0.,equal_nan=True)
    valid=np.isfinite(poses[:,0,0])
    if np.any(markers&outlines) or not np.array_equal(valid,markers|outlines):
        raise ArithmeticError('姿态来源记录不一致')
    pred_world=(poses[:,:,:3]@body.T).transpose(0,2,1)+poses[:,None,:,3]
    uv,depth=project(pred_world,T,P)
    pixels=uv.transpose(0,2,1,3)
    fitted=np.isfinite(obs[...,0])&valid[:,None,None]
    if np.any(depth.transpose(0,2,1)[fitted]<=0):
        raise ArithmeticError('实测物点位于参考相机后方')
    delta=pixels-obs
    errors=np.linalg.norm(delta,axis=-1)
    if not np.array_equal(fitted,np.isfinite(errors)):
        raise ArithmeticError('刚体测量数量异常')
    support=np.isfinite(xyz[...,0])
    dim=np.zeros(len(xyz),int)
    for i,row in enumerate(xyz):
        q=row[support[i]]
        if len(q)>1:
            dim[i]=np.linalg.matrix_rank(q[1:]-q[0])
    flags=validation_frames()
    detail={}
    for name,active in [('all',np.ones(len(xyz),bool)),('development',~flags),('held',flags)]:
        ids=active&markers
        matched=ids[:,None,None]&np.isfinite(direct)
        spans=[]
        for a,b in combinations(range(len(FOUR)),2):
            ref=np.linalg.norm(body[a]-body[b])*1000
            d=np.linalg.norm(xyz[active,a]-xyz[active,b],axis=-1)*1000-ref
            spans.append(dict(pair=[FOUR[a],FOUR[b]],reference_mm=float(ref),absolute_mm=summarize(abs(d))))
        detail[name]=dict(frames=int(active.sum()),marker_poses=int(ids.sum()),outline_only=int((active&outlines).sum()),
                          missing=int((active&~valid).sum()),direct_support=int((ids&(dim>=2)).sum()),
                          direct=summarize(direct[active]),rigid=summarize(errors[ids]),
                          direct_common=summarize(direct[matched]),rigid_common=summarize(errors[matched]),
                          outline_projected_only=summarize(errors[active&outlines]),
                          per_camera={c:summarize(errors[ids,j])for j,c in enumerate(AIR)},
                          per_point={p:summarize(errors[ids,:,j])for j,p in enumerate(FOUR)},spans=spans)
    save(out/'rigid_metrics.json',dict(**detail,
         note='白孔位姿中的刚体残差、各物点独立交会残差及同一观测子集分别统计。轮廓姿态不充当直接三维点，缺测不计作零误差。'))
    with (out/'rigid_residuals.npz').open('xb') as fp:
        np.savez(fp,frames=FRAMES,cameras=AIR,labels=FOUR,held=flags,marker=markers,outline=outlines,
                 residual_xy=delta,rigid_px=errors,direct_px=direct,affine_dim=dim,observed=fitted)
    table(out/'逐点刚体复核.csv',['帧号','相机','标记','预留帧','姿态来源','横向残差_px','纵向残差_px','刚体偏差_px','直接交会偏差_px'],
          ([int(FRAMES[i]),AIR[c],FOUR[k],int(flags[i]),
            '标记点' if markers[i] else ('轮廓' if outlines[i] else '未解'),
            *(list(delta[i,c,k])+[errors[i,c,k]] if valid[i] else ['','','']),
            direct[i,c,k] if np.isfinite(direct[i,c,k]) else '']
           for i,c,k in np.argwhere(np.isfinite(obs[...,0]))))
    print('整机刚体复核',detail['all']['rigid'],'直接三维支持帧',detail['all']['direct_support'],flush=True)
