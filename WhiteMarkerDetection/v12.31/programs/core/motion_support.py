"""开发段三机以上观测原样保留。双机项另需在两个相机内都具有独立连续身份与位移。"""
from collections import defaultdict
from itertools import combinations
import numpy as np


def qualified(groups,records,links):
    # links 是几何建图之前，两幅连续图各自给出的所有双向光流候选。
    # 任何单机内的一对多、多对一都切断身份，不从跨机几何选择分支。
    before=defaultdict(set)
    after=defaultdict(set)
    for u,v in links:
        a,b=records[u],records[v]
        if a['camera']!=b['camera'] or a['frame']+1!=b['frame']:
            raise ValueError('单机关系的时空索引不一致')
        before[v].add(u)
        after[u].add(v)
    chain={}
    for key,r in sorted(records.items()):
        if key!=r['row']:
            raise ValueError('原图索引错位')
        chain[key]=key
        if len(before[key])==1:
            last=next(iter(before[key]))
            if len(after[last])==1:
                chain[key]=chain[last]
    # 只有同一对机位的连续链在整个段内互为唯一对应，才可提供独立的双机证据。
    mapping=defaultdict(set)
    pairs=defaultdict(list)
    for index,members in enumerate(groups):
        rr=sorted(members,key=lambda k:records[k]['camera'])
        if len(set(records[k]['camera'] for k in rr))!=len(rr) or len(set(records[k]['frame'] for k in rr))!=1:
            raise ValueError('同组观测必须来自不同机位和同一帧')
        for a,b in combinations(rr,2):
            ca,cb=chain[a],chain[b]
            i,j=records[a]['camera'],records[b]['camera']
            mapping[ca,j].add(cb)
            mapping[cb,i].add(ca)
            pairs[(i,j,ca,cb)].append((index,a,b))
    # 只用各自原图上实测椭圆的方向支撑区。没有设置位移阈值，不靠相机估计深度。
    bounds={}
    for key,r in records.items():
        da,db,degree=r['ellipse']
        theta=np.deg2rad(degree)
        x,y=np.cos(theta),np.sin(theta)
        bounds[key]=(np.array(r['edge'][:2]),np.array([da*x,da*y])*.5,np.array([-db*y,db*x])*.5)
    def split(a,b):
        p,u,v=bounds[a]
        q,w,z=bounds[b]
        d=q-p
        return d@d>np.hypot(d@u,d@v)+np.hypot(d@w,d@z)
    witness={}
    for (c,d,t,v),events in pairs.items():
        if len(mapping[t,d])!=1 or len(mapping[v,c])!=1:
            continue
        for (i,a,b),(j,x,y) in combinations(events,2):
            if (i in witness or len(groups[i])>=3) and (j in witness or len(groups[j])>=3):
                continue
            if split(a,x) and split(b,y):
                if len(groups[i])==2:
                    witness.setdefault(i,j)
                if len(groups[j])==2:
                    witness.setdefault(j,i)
    return witness


def calibration_samples(frames,held,data,links):
    # 每个开发块独立建链。校准求解器只接收已剔除验证块、跨块边的原图测量。
    n=len(frames)
    if any(len(v)!=n for v in (held,data,links)) or np.any(np.diff(frames)!=1):
        raise ValueError('开发帧、掩码及相邻关系必须逐项对齐')
    batches=[]
    for i in np.flatnonzero(~held):
        j=int(i)
        local=bool(j%16 and not held[j-1])
        raw=data[j]
        if any(r['frame']!=frames[j] for r in raw):
            raise ValueError('开发观测的帧号不一致')
        edges=[(int(pair[0]),int(pair[1])) for pair in links[j]] if local else []
        batches.append((j,raw,edges))
    return batches
