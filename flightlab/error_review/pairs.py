"""同一时刻、编号与可见机位集合下的误差配对。全量统计作为分母独立保留。"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from extract import CAMERAS, require, table


def values(record):
    src = Path(record['source'])
    require(src.resolve() == src.absolute() and src.resolve().is_relative_to(Path.cwd()), '源路径异常')
    with np.load(src, allow_pickle=False) as f:
        err = f['error_px']
        obs = np.isfinite(f['obs'][...,0])
        times = f['timestamps']
        require(f['cameras'].tolist()==record['cams']==CAMERAS and
                f['identities'].tolist()==record['ids'] and
                np.array_equal(f['frames'], np.arange(record['first'],record['first']+record['n'])), '对应键不一致')
    require(obs.sum()==record['count'] and not (np.isfinite(err)&~obs).any(),'观测数不一致')
    out={'self':err}
    if 'hold' in record['metrics']:
        branch=record['route']
        root=src.parent if branch=='.' else src.parent.parent
        tag='single' if branch=='.' else branch
        arr=np.full_like(err,np.nan,dtype=float)
        for r in table(root/'核验'/(tag+'_固定对应留机.csv')):
            if r['预测偏差_px']:
                ix=int(r['帧'])-record['first'],CAMERAS.index(r['留出机']),record['ids'].index(r['身份'])
                require(np.isnan(arr[ix]) and obs[ix], '留机项无效')
                arr[ix]=float(r['预测偏差_px'])
        out['hold']=arr
    for k,a in out.items():
        s=record['metrics'][k]['stats']
        sel=a[np.isfinite(a)]
        require(sel.size==s[0] and (not sel.size or np.isclose(sel.mean(),s[1],rtol=0,atol=1e-11)), '全段均值不一致')
    # 同一个点的其他机位也必须相同，避免三视角和双视角交会混算。
    return dict(title=record['v']+'/'+record['route']+('_near' if record['extra'] else ''),
                obs=obs,time=times,ids=record['ids'],err=out)


def compare(left,right):
    require(np.array_equal(left['time'],right['time']) and left['ids']==right['ids'],'帧时钟或身份键不一致')
    same_view_set=(left['obs']==right['obs']).all(axis=1,keepdims=True)
    result={}
    for key in sorted(set(left['err']) & set(right['err'])):
        a,b=left['err'][key],right['err'][key]
        common=np.isfinite(a)&np.isfinite(b)
        same=common&same_view_set
        x,y=a[same],b[same]
        info={'common':int(common.sum()),'n':int(len(x)),
              'moments':int(same.any((1,2)).sum())}
        if len(x):
            info.update(left=float(x.mean()),right=float(y.mean()),diff=float((y-x).mean()),
                        leftWithin=int((x<=1).sum()),rightWithin=int((y<=1).sum()),
                        improved=int(((x>1)&(y<=1)).sum()),worsened=int(((x<=1)&(y>1)).sum()))
            require(info['rightWithin']-info['leftWithin']==info['improved']-info['worsened'],'阈值变化不守恒')
        result[key]=info
    return result


def cross_summary(settings):
    """逐次预测按像素取平均。十二次是否全部达标是布尔量，不参与像素统计。"""
    result={}
    paths=json.loads(settings.read_text('utf8'))['black_pairs']
    for version,filename in paths.items():
        src=Path(filename)
        require(src.resolve()==src.absolute() and src.resolve().is_relative_to(Path.cwd()),'互投文件必须在项目内')
        with np.load(src,allow_pickle=False) as f:
            test=f['holdout'].astype(bool)
            scores=f['error_px'].reshape(len(test),-1)
            require(scores.shape[1]==12 and np.isfinite(scores).all() and (scores>=0).all(),'互投记录不全')
            require(np.array_equal((scores<=1).all(1),f['pass_all12'].astype(bool)),'互投判据不一致')
            result[version]={}
            for label, part in [('全段',scores),('留出时段',scores[test]),('开发时段',scores[~test])]:
                result[version][label]=[int(part.size),float(part.mean()),float(np.median(part)),float(np.quantile(part,.95)),float(part.max()),int((part<=1).sum())]
    return result


def main():
    import gzip
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--cross',action='store_true',help='输入用互投配置，统计十二次预测误差')
    p=parser.parse_args()
    require(not p.output.exists() and p.output.resolve().is_relative_to(Path.cwd()),'需要项目内全新路径')
    if p.cross:
        result=cross_summary(p.input)
        with p.output.open('x',encoding='utf8') as file:
            json.dump(result,file,allow_nan=False,ensure_ascii=False)
        print('互投版本数',len(result))
        return
    data=[]
    for src in sorted(p.input.glob('*.json.gz')):
        with gzip.open(src,'rt',encoding='utf8') as f:
            row=json.load(f)
        if row['mode']=='white':
            data.append(values(row))
    result={a['title']+'|'+b['title']:compare(a,b) for a,b in itertools.combinations(data,2)}
    require(len(result)==len(data)*(len(data)-1)//2,'存在重复版本')
    with p.output.open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))
    print('配对路线',len(data),'配对数',len(result))


if __name__ == '__main__':
    main()
