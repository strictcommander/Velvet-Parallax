"""固定本折相机后，仅在本折开发时段重新定名并封存形状训练来源。"""
import numpy as np
from matcher import assignment,Photometry,EMPTY
from reconstruction import save,table
from tracks import FRAMES,AIR,FOUR


def counts(a,b,old,new):
    common=a&b
    added=b&~a
    lost=a&~b
    locations=np.linalg.norm(old[common]-new[common],axis=1)
    first=a.any(1)
    second=b.any(1)
    return dict(initial=int(a.sum()),current=int(b.sum()),shared=int(common.sum()),
                added=int(added.sum()),removed=int(lost.sum()),changed=int((locations>0).sum()),
                maximum_shift_px=float(locations.max())if len(locations)else None,
                spatial_initial=int(first.sum()),spatial_current=int(second.sum()),
                spatial_added=int((second&~first).sum()),spatial_removed=int((first&~second).sum()),
                frames_added=FRAMES[added.any((1,2))].tolist(),frames_removed=FRAMES[lost.any((1,2))].tolist())


def development(out,pool,points,photo,body,T,P,limit,held):
    # 以下调用发生在任何留机轨迹或全段标记观测产生之前。被保留时刻连候选都不传给定名。
    folder=out/'shape'
    folder.mkdir()
    restricted=[p if not held[i]else [EMPTY for _ in AIR]for i,p in enumerate(points)]
    allowed=set(FRAMES[~held].tolist())
    if any(f not in allowed for f,c,k in photo.centers):
        raise ArithmeticError('重定名前的光度缓存包含留出时刻')
    labels,_,detail=assignment(pool,restricted,body,T,P,limit,~held,set(range(len(AIR))),held)
    # 仍以本机原图的帧号、机号和单机候选编号为唯一缓存键。不复用标记身份或模板投影。
    reader=Photometry(restricted)
    reader.centers=photo.centers
    current=reader.refine(pool,labels)
    if np.isfinite(current[held]).any() or any(f not in allowed for f,c,k in reader.centers):
        raise ArithmeticError('最终开发身份跨越了留段')
    with np.load(out/'camera_models.npz')as m:
        np.testing.assert_array_equal(m['held'],held)
        np.testing.assert_array_equal(m['body'],body)
        np.testing.assert_array_equal(m['T'],T)
        fi=np.searchsorted(FRAMES,m['training_frames'])
        ki=m['training_markers']
        np.testing.assert_array_equal(m['training_frames'],FRAMES[fi])
        if held[fi].any() or len(np.unique(fi*len(FOUR)+ki))!=len(fi):
            raise ArithmeticError('初始标定样本跨段或重复')
        old=np.full_like(current,np.nan)
        old[fi,:,ki]=m['training_inputs']
    a=np.isfinite(old[...,0])
    seen=np.isfinite(current[...,0])
    b=seen&(seen.sum(1)>=2)[:,None,:]
    first=(a.sum(1)>=2).all(1)
    second=(b.sum(1)>=2).all(1)
    p=a&first[:,None,None]
    q=b&second[:,None,None]
    with (folder/'development.npz').open('xb')as fp:
        np.savez(fp,frames=FRAMES,held=held,body=body,T=T,P=P,cameras=AIR,identities=FOUR,
                 calibration=old,redetermined=current,initial_multiview=a,current_multiview=b,
                 initial_shape=first,current_shape=second)
    def rows():
        change=(a!=b)|(a&b&(old!=current).any(3))|(p!=q)
        for i,c,k in np.argwhere(change):
            yield [int(FRAMES[i]),AIR[c],FOUR[k],int(a[i,c,k]),int(b[i,c,k]),int(p[i,c,k]),int(q[i,c,k]),
                   *(old[i,c,k]if a[i,c,k]else['','']),*(current[i,c,k]if seen[i,c,k]else['',''])]
    table(folder/'开发重定名来源差异.csv',
          ['帧号','机位','标记','初标双目','重定名双目','初标四孔测深','重定名四孔测深','初标x','初标y','重定名x','重定名y'],rows())
    save(folder/'development.json',dict(development=int((~held).sum()),held=int(held.sum()),assignment=detail,
         multiview=counts(a,b,old,current),shape=counts(p,q,old,current),
         note='初标采用本折原相机求解的多机样本。固定最终标定后，对全部开发时段重新定名。形状统计仅使用此时各孔分别有双机实测的时刻。未改变相机、最终白孔测量或逐点三维。'))
