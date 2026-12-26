"""在排除目标相机的预测封存后读取独立单机定名，记录所有可比和不可比状态。"""
import numpy as np
from reconstruction import save,table,summarize
from tracks import FRAMES,AIR,FOUR,validation_frames
from shape_basis import STATES


def score(out,folder,held):
    with np.load(folder/'strict_sources.npz')as pred:
        np.testing.assert_array_equal(pred['held'],held)
        counts=pred['n_other_views']
        rigid=pred['projected_rigid']
        joint=pred['projected_shape']
        state=pred['state']
        dim=pred['directions']
    with np.load(out/'strict_view.npz')as source:
        np.testing.assert_array_equal(held,source['held'])
        np.testing.assert_array_equal(counts,source['n_other_views'])
        measured=source['observed']
        direct=source['error_direct']
        point=source['projected_direct']
    values=dict(observed=measured,n_other_views=counts,projected_rigid=rigid,projected_shape=joint,
                source_state=state,directions=dim,projected_direct=point,error_direct=direct,
                error_rigid=np.linalg.norm(rigid-measured,axis=3),error_shape=np.linalg.norm(joint-measured,axis=3))
    report(folder,held,values)


def combine(out):
    folder=out/'shape'
    folder.mkdir()
    keys=('observed','n_other_views','projected_rigid','projected_shape','source_state','directions',
          'projected_direct','error_direct','error_rigid','error_shape')
    fold=np.full(len(FRAMES),-1,np.int8)
    combined={}
    for j in range(5):
        with np.load(out/f'fold_{j}'/'shape'/'strict_shape.npz')as audit:
            held=validation_frames(j)
            np.testing.assert_array_equal(held,audit['held'])
            np.testing.assert_array_equal(FRAMES,audit['frames'])
            if np.any(fold[held]>=0):
                raise ArithmeticError('重复分配了独立验收帧')
            fold[held]=j
            for key in keys:
                data=audit[key]
                if j==0:
                    combined[key]=np.empty_like(data)
                combined[key][held]=data[held]
    if np.any(fold<0):
        raise ArithmeticError('独立验收漏掉时间段')
    combined['fold']=fold
    report(folder,fold>=0,combined)


def report(folder,held,v):
    state=v['source_state']
    measured=v['observed']
    n_other=v['n_other_views']
    direct=v['error_direct']
    rigid=v['error_rigid']
    shape=v['error_shape']
    dims=v['directions']
    labels=np.array(['本折开发时段','本机未独立定名','其他相机未形成有效姿态','附加模型可核'])
    status=np.zeros_like(n_other,np.int8)
    status[held]=1
    have=np.isfinite(measured[...,0])
    status[have]=2
    status[np.isfinite(shape)]=3
    if np.any(have[~held]) or np.any(n_other[~held]):
        raise ArithmeticError('留段之外出现独立机数据')
    if not np.array_equal(np.isfinite(shape),have&(state[:,:,None]==5)):
        raise ArithmeticError('附加模型核对状态不符')
    if np.any(np.isfinite(shape)&~np.isfinite(rigid)):
        raise ArithmeticError('没有刚体参照就生成了形状估计')
    for name in ('direct','rigid','shape'):
        expected=np.linalg.norm(v['projected_'+name]-measured,axis=3)
        np.testing.assert_allclose(expected,v['error_'+name],atol=1.e-10,rtol=0.,equal_nan=True)
    with (folder/'strict_shape.npz').open('xb')as fp:
        np.savez(fp,frames=FRAMES,held=held,cameras=AIR,identities=FOUR,state=status,state_labels=labels,
                 source_state_labels=STATES,**v)
    def key_stats(mask):
        eligible=mask&have
        common=eligible&np.isfinite(shape)
        direct_common=common&np.isfinite(direct)
        return dict(eligible=int(eligible.sum()),missing=int((eligible&~common).sum()),
                    rigid_all=summarize(rigid[eligible]),rigid_paired=summarize(rigid[common]),
                    shape=summarize(shape[common]),direct=summarize(direct[eligible]),
                    direct_paired=summarize(direct[direct_common]),shape_paired_direct=summarize(shape[direct_common]))
    regions=dict(all=have,other_multi=n_other>=2,other_single=n_other==1,other_absent=n_other==0)
    summary={name:key_stats(mask)for name,mask in regions.items()}
    summary['counts']={str(label):int((status==j).sum())for j,label in enumerate(labels)}
    summary['source_failures']={str(label):int(np.sum((state[:,:,None]==j)&have))for j,label in enumerate(STATES)}
    summary['held_frames']=int(held.sum())
    summary['per_camera']={camera:key_stats(np.arange(len(AIR))[None,:,None]==j)for j,camera in enumerate(AIR)}
    summary['per_block']={str(FRAMES[i]):key_stats(((np.arange(len(FRAMES))//16)==i//16)[:,None,None])
                          for i in range(0,len(FRAMES),16)if held[i]}
    summary['note']='两侧分别定名。只用其他机位数据估计刚体与形状，再对独立本机像点评分。无双机测深时只给模型预测，缺失不按零统计。使用本次开发相机模型和同批训练热图权重。'
    save(folder/'strict_shape.json',summary)
    def number(v):
        return float(v)if np.isfinite(v)else''
    def items():
        for i in np.flatnonzero(held):
            for c,camera in enumerate(AIR):
                for k,name in enumerate(FOUR):
                    yield [int(FRAMES[i]),camera,name,str(labels[status[i,c,k]]),int(n_other[i,c,k]),
                           str(STATES[state[i,c]]),int(dims[i,c]),number(direct[i,c,k]),
                           number(rigid[i,c,k]),number(shape[i,c,k])]
    table(folder/'留机形状分层.csv',
          ['帧号','留出相机','标记','核对状态','其他相机同名实测数','其他机姿态状态','可辨形状维数','独立交会_px','刚体预测_px','附加模型预测_px'],items())
    print('独立留机形状',summary['all']['shape'],'未解',summary['all']['missing'],flush=True)
