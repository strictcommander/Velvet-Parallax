"""固定标定、对应和测量方向，在所有留机来源组上求投影的一阶变化。"""
import json
import numpy as np
from camera_geometry import skew
from field_calibration import distortion


def derivatives(X, camera, T, P, layout):
    # 使用求解器最终坐标。左乘微旋转、世界系光心位移、等焦距镜头的列次序与标定一致。
    c=np.asarray(camera)
    R=T[c,:,:3]
    v=(R@X[...,None])[...,0]+T[c,:,3]
    if not np.isfinite(v).all() or not (v[:,2]>0.).all():
        raise ArithmeticError('参加投影的点不在相机前方')
    px,D,H=distortion(v,P[c],True)
    H[:,:,0]+=H[:,:,1]
    J=D@R
    G=np.zeros((len(c),2,len(layout['parameter_camera'])))
    for cam in range(len(T)):
        use=c==cam
        if not use.any():
            continue
        def cols(name):
            return np.flatnonzero((layout['parameter_camera']==cam)&(layout['parameter_kind']==name))
        rotation,center,lens=cols('rotation'),cols('center'),cols('lens')
        a=G[use]
        a[:,:,rotation]=-D[use]@skew(v[use])
        if center.size:
            a[:,:,center]=-J[use]
        a[:,:,lens]=H[use][:,:,layout['parameter_component'][lens]]
        G[use]=a
    return px,J,G


def propagate(X,source,target,M,T,P,layout):
    """矩阵 M 为来源像点的精度。此函数不接收目标观测、目标权重或候选。"""
    n,k=source.shape
    if (X.shape!=(n,3) or k not in (2,3) or M.shape!=(n,k,2,2) or target.shape!=(n,)
            or np.any((source<0)|(source>=len(T))) or np.any((target<0)|(target>=len(T)))
            or np.any(np.diff(np.sort(source,axis=1),axis=1)==0) or np.any(source==target[:,None])):
        raise ValueError('留机来源组的机位范围或组成不符')
    if not np.array_equal(M,M.swapaxes(2,3)) or not np.isfinite(M).all() or np.any(np.linalg.eigvalsh(M)<=0.):
        raise ArithmeticError('来源精度必须对称正定')
    _,J,G=derivatives(np.repeat(X,k,axis=0),source.ravel(),T,P,layout)
    xy,U,B=derivatives(X,target,T,P,layout)
    J=J.reshape(n,k,2,3)
    G=G.reshape(n,k,2,-1)
    # 最终三维交会的高斯牛顿近似。只含来源机，省略残差乘投影二阶导数。
    M_J=M@J
    H=(J.swapaxes(2,3)@M_J).sum(axis=1)
    if np.any(np.linalg.matrix_rank(H)!=3):
        raise ArithmeticError('来源交会末点的一阶系统不满秩')
    jac=np.linalg.solve(H,U.swapaxes(1,2)).swapaxes(1,2)
    local=jac[:,None]@M_J.swapaxes(2,3)
    source_cov=jac@U.swapaxes(1,2)
    direct=B-(local@G).sum(axis=1)
    shifts=direct@layout['action'].T
    block_cov=shifts@shifts.swapaxes(1,2)
    source_cov=(source_cov+source_cov.swapaxes(1,2))*.5
    if (not all(np.isfinite(a).all() for a in (xy,source_cov,block_cov,shifts,local))
            or np.any(np.linalg.eigvalsh(source_cov)<=0.)):
        raise ArithmeticError('一阶投影响应无效')
    return xy,local,shifts,source_cov,block_cov,np.linalg.cond(H)


def record(out,T,P,rows):
    # 原始配对表已经关闭。只抽取来源组及留出机编号，不读取目标像素或评分字段。
    records=[]
    with (out/'独立留机对应.jsonl').open(encoding='utf8') as fp:
        for i,line in enumerate(fp):
            packet=json.loads(line)
            start=len(records)
            for j,s in enumerate(packet['entries']):
                if s['kind']=='来源组':
                    if s['frame']!=packet['frame'] or s['excluded']!=packet['excluded']:
                        raise ValueError('留机明细错位')
                    records.append((i,s['frame'],s['excluded'],s['source_cameras'],s['source_rows'],s['source_xyz'],j))
            if len(records)-start!=packet['source_groups']:
                raise ValueError('来源组数量不符')
    if not records:
        raise ValueError('缺少留机来源组')
    n=len(records)
    with np.load(out/'标定分段.npz',allow_pickle=False) as f:
        layout={key:f[key] for key in ('block_index','parameter_camera','parameter_kind','parameter_component','action')}
    a=dict(line=np.asarray([r[0] for r in records]),frame=np.asarray([r[1] for r in records]),
           entry=np.asarray([r[6] for r in records]),target=np.asarray([r[2] for r in records]),rows=np.full((n,3),-1,dtype=np.int64),
           cameras=np.full((n,3),-1,dtype=np.int64),xyz=np.asarray([r[5] for r in records],float),
           block_index=layout['block_index'])
    for i,(_,frame,drop,cams,ids,xyz,_) in enumerate(records):
        if len(ids) not in (2,3) or len(ids)!=len(cams) or drop in cams or any(
                r<0 or rows[r]['row']!=r or rows[r]['camera']!=c or rows[r]['frame']!=frame
                for r,c in zip(ids,cams,strict=True)):
            raise ValueError('来源行与帧或机位不符')
        a['rows'][i,:len(ids)]=ids
        a['cameras'][i,:len(ids)]=cams
    t=a['target']
    z=(T[t,2,:3]*a['xyz']).sum(1)+T[t,2,3]
    if not np.isfinite(z).all() or (t<0).any() or (t>=len(T)).any():
        raise ArithmeticError('留出机位或深度无效')
    a['depth']=z
    a['valid']=z>0.
    for key,shape in dict(xy=(2,),local=(3,2,2),shifts=(2,len(a['block_index'])),
                          source_cov=(2,2),block_cov=(2,2),condition=()).items():
        a[key]=np.full((n,*shape),np.nan)
    size=(a['rows']>=0).sum(axis=1)
    for k in (2,3):
        active=np.flatnonzero((size==k)&a['valid'])
        for j in range(0,len(active),512):
            q=active[j:j+512]
            M=np.asarray([[rows[r]['precision'] for r in line] for line in a['rows'][q,:k]],float)
            (a['xy'][q],a['local'][q,:k],a['shifts'][q],a['source_cov'][q],
             a['block_cov'][q],a['condition'][q])=propagate(a['xyz'][q],a['cameras'][q,:k],t[q],M,T,P,layout)
    if not np.array_equal(a['valid'],np.isfinite(a['condition'])):
        raise ArithmeticError('未覆盖全部可投影的来源组')
    from w29_curvature import curvature_response
    extra=curvature_response(out,T,P,rows,a)
    if len(extra)!=6 or a.keys() & extra.keys():
        raise ValueError('留机曲率输出字段不符')
    a.update(extra)
    from w30_joint import estimate
    joint=estimate(out,T,P,rows,a)
    if len(joint)!=12 or a.keys() & joint.keys():
        raise ValueError('联合估计字段不符')
    a.update(joint)
    from w32_scale import calibrated
    scaled=calibrated(out,T,P,rows,a)
    if len(scaled)!=15 or a.keys() & scaled.keys():
        raise ValueError('散布比例与联合估计字段不符')
    a.update(scaled)
    with (out/'留机分段响应.npz').open('xb') as fp:
        np.savez(fp,**a)
