"""独立身份和留机附表。主解、单图材质与本模块不相互纠正，坐标皆来自本轮原图。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import numpy as np
from identity_core import stereo_history,independent_graph
from calibration_io import save


def _worker(job):
    # 进程输入只含本侧原始实测与本侧双向光流。相机模型在开发阶段已确定。
    frames,drop,raw,links,T,P,gate,first=job
    if any(r['camera']==drop for entries in raw.values() for r in entries):
        raise ArithmeticError('待检单机进入来源侧求解')
    if list(first)!=frames or any(first[f] is None for f in frames):
        raise ArithmeticError('身份计算缺少同帧来源侧的首轮几何量')
    records,chains=stereo_history(frames,raw,links,T,P,gate,first=first,excluded=drop)
    return frames,drop,records,chains


def _jobs(frames,held,data,links,rows,T,P,gate,geometry):
    edges=np.flatnonzero(np.r_[True,held[1:]!=held[:-1],True])
    for first,last in zip(edges[:-1],edges[1:],strict=True):
        if links[first]:
            raise ValueError('身份计算的光流边跨越了时段边界')
        fs=frames[first:last].tolist()
        expose=range(-1,len(P))if held[first]else (-1,)
        for drop in expose:
            raw={f:[r for r in group if r['camera']!=drop]for f,group in zip(fs,data[first:last],strict=True)}
            arcs=[(int(u),int(v))for entries in links[first:last]for u,v,_,_ in entries if rows[u]['camera']!=drop]
            # 只发送此段此侧的原始几何量，不传全机、其他侧或目标预测。
            yield fs,drop,raw,arcs,T,P,gate,{f:geometry[f,drop] for f in fs}


def _write(fp,entry):
    fp.write(json.dumps(entry,allow_nan=False,ensure_ascii=False,separators=(',',':'))+'\n')


def _times(evidence):
    return sorted({f for edge in evidence for f in edge['frames']})


def _csv_item(entry):
    # 空值不能变成零。表中每一个来源组均进入来源分母，单机未指定来源的观测另外列出。
    text=lambda v:json.dumps(v,allow_nan=False,ensure_ascii=False,separators=(',',':'))if v is not None else ''
    x,y=entry['observed'] if entry['observed'] is not None else ('','')
    u,v=entry['projected'] if entry['projected'] is not None else ('','')
    return [entry['kind'],entry['frame'],entry['excluded'],entry['camera'],entry['timestamp'],entry['target_row'],
            entry['target_candidate'],entry['target_chain'],entry['source_id'],text(entry['source_cameras']),
            text(entry['source_rows']),text(entry['source_candidates']),text(entry['source_timestamps']),
            text(entry['source_pixels']),x,y,u,v,entry['error_px'],entry['reason'],text(entry['direct_support']),
            text(entry['support_frames']),text(entry['evidence']),text(entry['component_targets'])]


def _hold(fp,writer,frames,scope,drop,source,chains,rows,data,adj,cams,ticks,T,P,summary):
    # 到这一步才读取被留机的链。测量号与原图候选号分别保留，不能混用。
    origin=int(frames[0])
    target={f:[r for r in data[f-origin]if r['camera']==drop]for f in scope}
    target_links=[(int(a),int(b))for f in scope for a,b,_,_ in adj[f-origin] if rows[a]['camera']==drop]
    independent_graph(scope,source,target,target_links,T,P,drop)
    for f in scope:
        i=f-origin
        q=source[f]
        matched=set()
        entries=[]
        basic=dict(frame=f,excluded=drop,camera=cams[drop],timestamp=int(ticks[i,drop]))
        for g in q['groups']:
            ids=g['rows']
            cams0=[rows[k]['camera']for k in ids]
            if drop in cams0 or len(set(cams0))!=len(ids):
                raise ArithmeticError('来源机组合错误')
            evidence=g['evidence']
            times=_times(evidence)
            if f in times or not set(times).issubset(scope):
                raise ArithmeticError('身份依据出现当前时刻或越过隔离时段')
            j=g['target']
            assigned=j>=0
            obs=None
            err=None
            if assigned:
                if not times or j in matched or rows[j]['frame']!=f or rows[j]['camera']!=drop or g['prediction'] is None:
                    raise ArithmeticError('匿名留机配对缺少独立依据')
                obs=rows[j]['point']
                # 当前帧的图像距离只在对应明确后计算，绝不用于选择、调参或筛样本。
                err=float(np.linalg.norm(np.asarray(obs)-g['prediction']))
                matched.add(j)
                summary['errors'].append(err)
            summary['source'][g['reason']]+=1
            summary['new_source']+=int(not g['original'])
            entry=dict(**basic,kind='来源组',source_cameras=cams0,source_rows=ids,
                source_candidates=[rows[k]['index']for k in ids],
                source_timestamps=[int(ticks[i,c])for c in cams0],source_pixels=[rows[k]['point']for k in ids],
                source_id=g['confirmed_id'],source_node=g['chain'],source_unique=g['unique'],
                source_mono=[chains[k]for k in ids],source_omissions=g.get('without_camera'),
                source_original=g['original'],source_xyz=g['xyz'],source_errors=g['errors'],
                target_row=j if assigned else None,target_candidate=rows[j]['index']if assigned else None,
                target_chain=q['target_chains'][j]if assigned else None,observed=obs,projected=g['prediction'],
                error_px=err,reason=g['reason'],support_frames=times,direct_support=g['direct_support'],
                evidence=evidence,component_targets=g['component_targets'],agreement=g['agreement'])
            entries.append(entry)
            writer.writerow(_csv_item(entry))
        for j in q['targets']:
            if j in matched:
                summary['target']['两侧唯一']+=1
                continue
            history=q['target_history'][j]
            if q['target_ambiguity'][j]:
                reason='跨机时间关系冲突'
            elif not history:
                reason='无其他时刻证据'
            else:
                reason='当前无可核验的来源组'
            times=_times(history)
            if f in times or not set(times).issubset(scope):
                raise ArithmeticError('单机附表引用了当前时刻')
            summary['target'][reason]+=1
            entry=dict(**basic,kind='未配对单机观测',source_cameras=None,source_rows=None,
                source_candidates=None,source_timestamps=None,source_pixels=None,source_id=None,
                target_row=j,target_candidate=rows[j]['index'],target_chain=q['target_chains'][j],
                observed=rows[j]['point'],projected=None,error_px=None,reason=reason,
                support_frames=times,direct_support=[],evidence=history,component_targets=None)
            entries.append(entry)
            writer.writerow(_csv_item(entry))
        # 当前未能形成三维的来源候选也保留，不将它们当作可核验三维。
        src=[dict(row=k,camera=rows[k]['camera'],candidate=rows[k]['index'],state=state)
             for k,state in q['state'].items()if state!='直接交会']
        summary['source_unmatched']+=len(src)
        summary['refuted']+=len(q['refuted'])
        _write(fp,dict(**basic,start=scope[0],stop=scope[-1],source_groups=len(q['groups']),
             target_measurements=len(q['targets']),entries=entries,other_source_measurements=src,refuted=q['refuted']))


def _summary(errors):
    x=np.asarray(errors,dtype=float)
    if not np.isfinite(x).all():
        raise ArithmeticError('独立留机出现非有限误差')
    return dict(n=len(x),mean=float(x.mean())if len(x)else None,p95=float(np.quantile(x,.95))if len(x)else None,
                maximum=float(x.max())if len(x)else None,within_1px=int((x<=1.).sum()))


def solve_identity(out,workers,T,P,frames,cams,ticks,held,data,links,gate,*,geometry):
    if np.any(np.diff(frames)!=1)or ticks.shape!=(len(frames),len(cams)) or len(data)!=len(links) or len(data)!=len(frames):
        raise ValueError('时间链需要连续原帧和完整原始时戳')
    rows=[r for rr in data for r in rr]
    n=len(rows)
    if not all(r['row']==i for i,r in enumerate(rows)):
        raise ArithmeticError('原图行号不连续')
    origin=int(frames[0])
    row_frame=np.array([r['frame']-origin for r in rows],dtype=np.int64)
    row_cam=np.array([r['camera']for r in rows],dtype=np.int64)
    local=np.array([r['index']for r in rows],dtype=np.int64)
    group_index=np.full(n,-1,np.int64)
    mono=np.full(n,-1,np.int64)
    group_id=np.full(n,-1,np.int64)
    residual=np.full(n,np.nan)
    state=[None]*n
    all_groups=[]
    tested=np.zeros(ticks.shape,dtype=bool)
    summary=dict(errors=[],source=Counter(),target=Counter(),new_source=0,refuted=0,source_unmatched=0)
    counters=Counter()
    completed=[]
    with (out/'互斥交会.jsonl').open('x',encoding='utf8')as whole, \
         (out/'独立留机对应.jsonl').open('x',encoding='utf8')as blind, \
         (out/'独立留机对应.csv').open('x',encoding='utf-8-sig',newline='')as links_table, \
         (out/'切机身份.csv').open('x',encoding='utf-8-sig',newline='')as depth_table, \
         ProcessPoolExecutor(max_workers=workers)as pool:
        writer=csv.writer(links_table)
        writer.writerow(['记录类别','原帧号','目标机下标','目标相机','目标原始时戳','目标测量号','目标本图候选号','目标单机链',
            '来源切机身份','来源机下标','来源测量号','来源本图候选号','来源原时戳','来源原图像素','目标实测x','目标实测y',
            '预测x','预测y','独立误差px','状态','直接见证原帧','分量证据原帧','非本时刻的跨侧关系','当前分量单机候选行'])
        depth=csv.writer(depth_table)
        depth.writerow(['互斥组号','原帧号','留出','切机身份','身份状态','直接证据原帧','相机下标','来源测量号','本图候选号',
            '原时戳','X_m','Y_m','Z_m','各机回投px','原始直接交会','逐机移除的连通分量'])
        for scope,drop,parts,chains in pool.map(_worker,_jobs(frames,held,data,links,rows,T,P,gate,geometry)):
            for f in scope:
                q=parts[f]
                initial={tuple(sorted(g['rows'])) for g in q['initial']}
                for g in q['groups']:
                    g['original']=tuple(sorted(g['rows']))in initial
            if drop>=0:
                ix=np.array(scope)-origin
                if not held[ix].all()or tested[ix,drop].any():
                    raise ArithmeticError('重复检验或留出时段错误')
                _hold(blind,writer,frames,scope,drop,parts,chains,rows,data,links,cams,ticks,T,P,summary)
                tested[ix,drop]=True
                continue
            for f in scope:
                i=f-origin
                completed.append(f)
                q=parts[f]
                counters['initial']+=len(q['initial'])
                counters['refuted']+=len(q['refuted'])
                for k,s in q['state'].items():
                    if state[k] is not None or row_frame[k]!=i:
                        raise ArithmeticError('观测重复计入某时刻')
                    state[k]=s
                    mono[k]=chains[k]
                for g in q['groups']:
                    j=len(all_groups)
                    g['group']=j
                    rr=g['rows']
                    key=g['confirmed_id']
                    if len(set(row_cam[rr]))!=len(rr)or np.any(group_index[rr]>=0):
                        raise ArithmeticError('同帧观测重复归属')
                    group_index[rr]=j
                    if key is not None:
                        group_id[rr]=key
                    residual[rr]=g['errors']
                    all_groups.append((i,g))
                    label='切机后仍连通'if key is not None else '同帧互斥冲突'if not g['unique']else '无其他独立时刻'
                    counters['added']+=int(not g['original'])
                    counters['temporal']+=int(key is not None)
                    counters['conflicts']+=int(not g['unique'])
                    depth.writerow([j,f,int(held[i]),key,label,json.dumps(g['direct_epochs']),json.dumps(row_cam[rr].tolist()),
                        json.dumps(rr),json.dumps(local[rr].tolist()),json.dumps(ticks[i,row_cam[rr]].tolist()),*g['xyz'],
                        json.dumps(g['errors']),int(g['original']),json.dumps(g.get('without_camera')) if g['unique']else ''])
                _write(whole,dict(frame=f,held=bool(held[i]),start=scope[0],stop=scope[-1],**q))
    if completed!=frames.tolist() or not np.array_equal(tested,np.broadcast_to(held[:,None],ticks.shape)):
        raise ArithmeticError('未完整记录所有原帧或所有留机')
    if any(s is None for s in state)or np.any(mono<0)or not np.array_equal(np.isfinite(residual),group_index>=0):
        raise ArithmeticError('缺少某次原图观测的交会状态')
    if sum(summary['target'].values())!=int(held[row_frame].sum())or summary['target']['两侧唯一']!=len(summary['errors']):
        raise ArithmeticError('留机原始目标数不符')
    if summary['source']['两侧唯一']!=len(summary['errors']):
        raise ArithmeticError('留机原始来源数不符')
    m=len(all_groups)
    group_frame=np.asarray([i for i,g in all_groups],dtype=np.int64)
    xyz=np.asarray([g['xyz']for i,g in all_groups],dtype=float).reshape(m,3)
    track=np.asarray([g['confirmed_id']if g['confirmed_id']is not None else -1 for i,g in all_groups],dtype=np.int64)
    with (out/'identity.npz').open('xb')as fp:
        np.savez(fp,frames=frames,cameras=cams,timestamps=ticks,held=held,frame_index=row_frame,camera_index=row_cam,
            local_index=local,monocular_chain=mono,group_index=group_index,track_index=group_id,error_px=residual,
            status=np.asarray(state,dtype=str),group_frame=group_frame,group_track=track,xyz=xyz,
            group_views=np.asarray([len(g['rows'])for i,g in all_groups],dtype=np.int64),
            group_original=np.asarray([g['original']for i,g in all_groups],dtype=bool),
            group_consistent=np.asarray([g['unique']for i,g in all_groups],dtype=bool))
    report=dict(complete=True,frames=len(frames),held=int(held.sum()),measurements=n,groups=m,tracked=int((group_id>=0).sum()),
            tracks=len(set(track[track>=0])),without_depth=int((group_index<0).sum()),direct=dict(counters),
            hold_source=sum(summary['source'].values()),hold_target=sum(summary['target'].values()),
            hold_source_states=dict(summary['source']),hold_target_states=dict(summary['target']),
            hold_other_source_rows=summary['source_unmatched'],hold_added=summary['new_source'],
            hold_refuted=summary['refuted'],hold_errors=_summary(summary['errors']),
            definition='同一时刻的不同实测不能占用同机同一身份。每次去掉一台机位的时间边，均保持连通才给出跨时编号。只保留直接交会时刻。切机身份为最早一次直接交会的最小实测号，非连续整数。',
            identity='当前时刻全部跨侧关系均移除。用其余时刻的投影与实测支撑区相容证据建立关联，分量多解时保留空标识。来源编号只在自身机位组合和连续时段内有效。',
            indices='相机下标、测量号和本图候选号从零开始。坐标沿用原图左上像素中心为零，三维单位米。空标识在 NPZ 中为 -1。无来源的单机实测另列，不与三维投影分母相加。')
    save(out/'identity_summary.json',report)
    # 全部位置和配对结果写完后才核对位置敏感性，不向上游传值。
    from w28_response import record
    record(out,T,P,rows)
    return report
