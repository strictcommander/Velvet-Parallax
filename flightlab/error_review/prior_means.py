"""按原发布口径补算历史均值，限于已经存档的测量。不启动检测或跟踪。"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from extract import one, require, summary
from tracks import legacy
from rig_evidence import triangulate


def archive(folder):
    name=json.loads((folder/'当前运行.json').read_text('utf8'))['run']
    result=folder/'results'/name
    require(result.is_dir() and result.parent==folder/'results' and result.absolute()==result.resolve(),'存档目录不符')
    return result


def historical():
    stats={}
    root=Path('flightlab')
    def record(label,errors,src):
        valid=errors[np.isfinite(errors)]
        require(valid.size and (valid>=0).all() and not np.isinf(errors).any(),'误差值不完整')
        require(label not in stats,'重复归档')
        stats[label]=dict(stats=summary(valid),source=src.as_posix())

    # 只读取当年片段核查所用的参考坐标，排除每批自身查询的起点。
    ref=legacy()
    methods=['v7_CoTracker3','v7.1_BootsTAPIR','v7.2_TAPNext++']
    refined=archive(root/'v7.3')/'measured.npz'
    with np.load(refined,allow_pickle=False) as z:
        for j,method in enumerate(methods):
            raw=archive(root/method)/'raw.npz'
            with np.load(raw,allow_pickle=False) as f:
                require(np.array_equal(f['clips'],z['clips']),'两轮片段不同')
                ref_xy=np.stack([ref[t:t+16,c] for c,t in f['clips']])
                ref_xy[:,0]=np.nan
                d=np.linalg.norm(f['xy']-ref_xy,axis=-1)
                record(method.split('_')[0],d[f['seen'].astype(bool)],raw)
                record('v7.3/'+method.split('_')[1],np.linalg.norm(z['xy'][j]-ref_xy,axis=-1),refined)
    mat=loadmat(one(Path('单点跟踪'),'三点跟踪结果*/tracking.mat'))
    for v,source in [('v7.4',archive(root/'v7.4_CoTracker3')/'tracks.npz'),
                     ('v7.5',archive(root/'v7.5')/'artifacts/target.npz')]:
        with np.load(source,allow_pickle=False) as f:
            require(np.array_equal(f['frame'].ravel(),mat['frame'].ravel()),'单机图像顺序不符')
            record(v,np.linalg.norm(f['xy' if v=='v7.4' else 'pos']-mat['ref_xy_zero'],axis=-1),source)
    paths={'v8':'v8_HeatmapCNN',**{f'v8.{j}':f'v8.{j}' for j in range(1,8)},
           'v8.8':'work/speed_r2/peaks1/v8.8','v8.9':'work/speed_r2/seeds1/v8.9',
           'v8.10':'work/learning_r2/formal/v8.10_对称中心','v8.11':'work/speed_r2/sym1/v8.11_逐帧对称中心',
           'v8.12':'work/learning_r2/gradient/v8.12_背景光度','v8.13':'work/speed_r2/over1/v8.13_并行对称中心',
           'v9':'work/landmark_review/v9_EllipseNet','v9.1':'work/landmark_review/v9.1',
           'v10':'v10','v10.1':'v10.1','v10.2':'v10.2'}
    for v,folder in paths.items():
        d=archive(root/folder)
        if v in {'v8.10','v8.12','v9','v9.1'}:
            # 四个实验的历史记录仅保存观测和相机，沿用当次的直接交会公式。
            src=d/'association.npz'
            with np.load(src,allow_pickle=False) as f:
                errors=triangulate(f['obs'].transpose(0,2,1,3),f['T'],f['P'])[1]
        else:
            src=d/'artifacts/world.npz'
            with np.load(src,allow_pickle=False) as f:
                errors=f['reprojection']
        record(v,errors,src)
    return stats


def common_camera():
    # 按原始版本全表的统一相机口径计算。仅汇总表复核使用，不会修改任何一版的跟踪和几何结果。
    root=Path('flightlab')
    cal=archive(root/'v8.2')/'association.npz'
    paths={'v8':'v8_HeatmapCNN','v8.1':'v8.1','v9':'work/landmark_review/v9_EllipseNet','v9.1':'work/landmark_review/v9.1'}
    result={}
    with np.load(cal,allow_pickle=False) as ref:
        for v,folder in paths.items():
            src=archive(root/folder)/'association.npz'
            with np.load(src,allow_pickle=False) as f:
                errors=triangulate(f['obs'].transpose(0,2,1,3),ref['T'],ref['P'])[1]
            result[v]=dict(stats=summary(errors[np.isfinite(errors)]),source=src.as_posix(),cameras=cal.as_posix())
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--common',action='store_true',help='原始总表的四个统一相机复核项')
    p=parser.parse_args()
    require(p.output.resolve().is_relative_to(Path.cwd()) and not p.output.exists(),'需使用项目内的全新输出')
    rows=common_camera() if p.common else historical()
    with p.output.open('x',encoding='utf8') as out:
        json.dump(rows,out,ensure_ascii=False,allow_nan=False)
    print('历史路线',len(rows))


if __name__=='__main__':
    main()
