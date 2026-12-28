"""独立时序和同机互斥确定编号。依据其他时刻的支持，不按当前帧距离挑选。"""
from collections import defaultdict
from copy import deepcopy
from faithful import common_groups
from consensus import forced_pairs
import numpy as np
from circles import geometric_edges,components,group_positions
from field_calibration import distortion


def monocular(frames,series,links):
    # 已把不允许的机位和时段拿掉；逐机独立延续，交叉或分叉处不选边。
    before=defaultdict(set)
    after=defaultdict(set)
    rows={r['row']:r for f in frames for r in series[f]}
    for a,b in links:
        if rows[a]['camera']!=rows[b]['camera'] or rows[a]['frame']+1!=rows[b]['frame']:
            raise ArithmeticError('时间边越过单机相邻范围')
        before[b].add(a)
        after[a].add(b)
    chain={}
    active=defaultdict(set)
    # 原始编号在采集时间上递增。链号为其首项测量行号。
    for k,row in sorted(rows.items()):
        a=next(iter(before[k])) if len(before[k])==1 else None
        chain[k]=chain[a] if a is not None and len(after[a])==1 else k
        slot=(int(row['frame']),int(row['camera']))
        if slot in active[chain[k]]:
            raise ArithmeticError('单机链存在同时刻多个观测')
        active[chain[k]].add(slot)
    return chain,active


def constraints(active,anchors):
    # 等价关系的传递闭包。分量内部出现相同时间和机位时，整个分量不具备唯一性。
    adjacency=defaultdict(set)
    for group in anchors:
        if not group:
            raise ValueError('空证据组')
        for v in group[1:]:
            adjacency[group[0]].add(v)
            adjacency[v].add(group[0])
    assigned={}
    support={}
    bad=set()
    for start in sorted(active):
        if start in assigned:
            continue
        occupied=set()
        todo=[start]
        while todo:
            u=todo.pop()
            if u in assigned:
                continue
            assigned[u]=start
            if occupied&active[u]:
                bad.add(start)
            occupied.update(active[u])
            todo.extend(adjacency[u])
        support[start]=occupied
    return assigned,support,bad


def groups_in_frame(raw,edges,T,P,gate,packet=None):
    # 所有相机都必须有独立实测、成对兼容且不存在其他等价解释。
    state={r['row']:'孤立' for r in raw}
    parts=[]
    for members,closed in components(set(range(len(raw))),edges,gate):
        if not closed:
            for j in members:
                state[raw[j]['row']]='几何多解'
        elif len(members)>=2:
            parts.append(members)
    output=[]
    if packet is not None:
        arrays=packet.positions(parts)
    if parts:
        X,error,ok=group_positions(parts,raw,T,P) if packet is None else arrays
        for k,part in enumerate(parts):
            rr=[raw[j]['row'] for j in part]
            if ok[k]!='成功':
                why=str(ok[k])
            elif np.nanmax(error[k])>gate:
                why='联合交会超限'
            else:
                why='直接交会'
                observer=[raw[j]['camera'] for j in part]
                output.append(dict(rows=rr,xyz=X[k].tolist(),errors=error[k,observer].tolist()))
            for r in rr:
                state[r]=why
    return output,state


def precompute(frames,data,links,T,P,gate,*,first=None,excluded=-1):
    chain,active=monocular(frames,data,links)
    initial={}
    first_state={}
    potential={}
    history=defaultdict(list)
    for f in frames:
        rr=data[f]
        packet=None if first is None else first[f]
        if packet is None:
            proposed,_=geometric_edges(rr,T,P,gate)
        else:
            proposed=packet.check(f,excluded,rr,T,P,gate)
        edges=[(u,v,d) for u,v,d,a,b in proposed if max(d/gate,a,b)<=1.]
        potential[f]=edges
        initial[f],first_state[f]=groups_in_frame(rr,edges,T,P,gate,packet)
        history[f]=[[chain[k] for k in g['rows']] for g in initial[f]]
    result={}
    for f in frames:
        # 只用当前时刻以外的已成组实测。各机链在当前帧的存在性是互斥事实，不能作为坐标。
        graph=[group for g in frames if g!=f for group in history[g]]
        root,occupied,conflicts=constraints(active,graph)
        rr=data[f]
        edges=[]
        rejected=[]
        for a,b,d in potential[f]:
            u,v=rr[a]['row'],rr[b]['row']
            i,j=root[chain[u]],root[chain[v]]
            clash=occupied[i]&occupied[j] if i!=j else set()
            # 两端所属分量各自一致、合并却将同一机位同一时刻两个不同点强作同名，才可反证。
            if i not in conflicts and j not in conflicts and clash:
                rejected.append(dict(rows=[u,v],left=i,right=j,overlap=sorted(clash)))
            else:
                edges.append((a,b,d))
        # 每次只处理本段同一来源侧。若没有任何边被反证，两次交会的输入逐项相同。
        # 后续会给最终组追加编号和证据，必须让第一轮的记录保持独立。
        if rejected:
            # 边被反证则永远重新建组与求解，不按行号寻找部分交集。
            final,state=groups_in_frame(rr,edges,T,P,gate)
        else:
            final=deepcopy(initial[f])
            state=first_state[f]
        result[f]=dict(groups=final,initial=initial[f],state=state,refuted=rejected)
    # 所有时刻共同再查一遍。若同时加入其他时刻的直接观测会出现多解，仅保留几何量。
    identities=[[chain[r] for r in g['rows']]for f in frames for g in result[f]['groups']]
    root,support,failed=constraints(active,identities)
    bytime=defaultdict(list)
    for f in frames:
        for g in result[f]['groups']:
            t=root[chain[g['rows'][0]]]
            if any(root[chain[j]]!=t for j in g['rows']):
                raise ArithmeticError('同组三维观测落入不同时间分量')
            bytime[f,t].append(g)
            g['chain']=t
    failed.update(t for (f,t),groups in bytime.items() if len(groups)!=1)
    for (f,t),groups in bytime.items():
        for g in groups:
            g['unique']=t not in failed
    return result,root,chain


def independent_graph(frames,source,targets,target_links,T,P,dropped):
    # 三机侧的候选和身份已封存。这里才开放单机原图事实，不能回写三机的任何选择。
    chain,rawtarget=monocular(frames,targets,target_links)
    active=defaultdict(set)
    anchors=defaultdict(list)
    ids={}
    for f in frames:
        for r in targets[f]:
            if r['camera']!=dropped:
                raise ArithmeticError('单机侧出现其他相机数据')
            key=chain[r['row']]
            active[key].add((f,1))
            ids[f,key]=r['row']
        for g in source[f]['groups']:
            key=g['chain']
            X=np.asarray(g['xyz'])
            z=T[dropped,:,:3]@X+T[dropped,:,3]
            g['prediction']=distortion(z,P[dropped]).tolist() if z[2]>0 else None
            if not g['unique']:
                continue
            if key in rawtarget:
                raise ArithmeticError('三机和目标机使用了同一实测')
            active[key].add((f,0))
            if g['prediction'] is None:
                continue
            for r in targets[f]:
                delta=np.asarray(g['prediction'])-r['edge'][:2]
                a,b,angle=r['ellipse']
                u,v=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
                x,y=delta
                inside=(2*(u*x+v*y)/a)**2+(2*(u*y-v*x)/b)**2<=1
                if inside:
                    anchors[f].append([key,chain[r['row']]])
    # 整个受检时刻的跨侧关系都拿掉，不能用同帧别的孔或近邻距离协助分配。
    for f in frames:
        proof=defaultdict(list)
        for moment in frames:
            if moment==f:
                continue
            for pair in anchors[moment]:
                proof[tuple(pair)].append(moment)
        graph=sorted(proof)
        root,support,conflicts=constraints(active,graph)
        paired={}
        confirmed=set()
        graph_evidence=defaultdict(list)
        choices=defaultdict(list)
        for a,b in graph:
            if root[a]!=root[b]:
                raise ArithmeticError('跨侧证据不在同一分量')
            graph_evidence[root[a]].append(dict(source=a,target=b,frames=proof[a,b]))
        # 每个分量的证据由其他时刻提供。相容分量保留全部边；
        # 有互斥约束的分量精确求解全部最优分组的公共关系。
        agreement={}
        for comp in sorted(conflicts):
            items=graph_evidence[comp]
            claims={(e['source'],e['target']):e['frames']for e in items}
            if len(items)!=len(claims) or any(f in ts or len(set(ts))!=len(ts)for ts in claims.values()):
                raise ArithmeticError('跨侧证据重复或包含当前帧')
            forced,cost,optima=forced_pairs(active,claims)
            agreement[comp]=(forced,dict(total=sum(map(len,claims.values())),cost=cost,optima=optima))
        for r in targets[f]:
            t=root[chain[r['row']]]
            choices[t].append(r['row'])
            if t not in conflicts:
                if t in paired:
                    raise ArithmeticError('单机分量遗漏同时刻冲突')
                paired[t]=r['row']
        for g in source[f]['groups']:
            g['target']=-1
            key=g['chain']
            g['evidence']=graph_evidence[root[key]] if g['unique'] else []
            g['component_targets']=choices[root[key]] if g['unique'] else []
            g['direct_support']=[]
            g['agreement']=None
            match=None
            if g['unique']:
                comp=root[key]
                if comp in agreement:
                    forced,report=agreement[comp]
                    rows=[r for r in choices[comp]if tuple(sorted((key,chain[r])))in forced]
                    if len(rows)>1:
                        raise ArithmeticError('最优分组同时指认多个目标')
                    g['agreement']=dict(**report,forced_targets=rows)
                    if rows:
                        match=rows[0]
                elif comp in paired:
                    match=paired[comp]
            if not g['unique']:
                g['reason']='来源时间关系冲突'
            elif match is None and root[key] in conflicts:
                g['reason']='跨机时间关系冲突'
            elif match is None:
                g['reason']='无其他时刻证据' if not any(key in pair for pair in graph) else '对侧在当前时刻无可测节点'
            elif g['prediction'] is None:
                g['reason']='投影无正深'
            else:
                g['target']=match
                g['reason']='两侧唯一'
                g['direct_support']=proof.get((key,chain[g['target']]),[])
                if g['target'] in confirmed:
                    raise ArithmeticError('同一单机观测重复使用')
                confirmed.add(g['target'])
        source[f]['targets']=[r['row'] for r in targets[f]]
        source[f]['target_chains']={r['row']:chain[r['row']] for r in targets[f]}
        source[f]['target_ambiguity']={r['row']:root[chain[r['row']]] in conflicts for r in targets[f]}
        source[f]['target_history']={r['row']:graph_evidence[root[chain[r['row']]]] for r in targets[f]}
    return source


def robust_partition(nodes,chain,which):
    # 每次去掉一台相机的全部时间边。各次连通关系取交集，结果仍是等价关系。
    cameras=sorted(set(which.values()))
    witnesses=[[] for node in nodes]
    for omit in cameras:
        parent=list(range(len(nodes)))
        def find(a):
            while parent[a]!=a:
                parent[a]=parent[parent[a]]
                a=parent[a]
            return a
        owners={}
        for j,rows in enumerate(nodes):
            for row in rows:
                if which[row]==omit:
                    continue
                k=chain[row]
                anchor=owners.setdefault(k,j)
                a,b=find(j),find(anchor)
                if a!=b:
                    parent[max(a,b)]=min(a,b)
        for j,key in enumerate(witnesses):
            key.append(min(nodes[find(j)]))
    return cameras,[tuple(key)for key in witnesses]


def stereo_history(frames,data,links,T,P,gate,*,first=None,excluded=-1):
    source,root,chain=precompute(frames,data,links,T,P,gate,first=first,excluded=excluded)
    by_camera={r['row']:r['camera']for f in frames for r in data[f]}
    groups=[g for f in frames for g in source[f]['groups']]
    # 直接交会仍是原始几何结果。连续编号只使用在全部极大相容解释中都没有争议的组。
    conflict=defaultdict(list)
    for f in frames:
        for g in source[f]['groups']:
            if not g['unique']:
                conflict[g['chain']].append((f,g))
    if conflict:
        active=defaultdict(set)
        for f in frames:
            for row in data[f]:
                active[chain[row['row']]].add((int(f),int(row['camera'])))
        for key,items in conflict.items():
            claims=[(int(t),tuple(int(chain[r]) for r in g['rows'])) for t,g in items]
            required,modes=common_groups(active,claims)
            for j,(_,g)in enumerate(items):
                g['unique']=bool(required[j])
                g['maximal_sets']=len(modes)
                g['included_sets']=sum(bool(m&(1<<j)) for m in modes)
                g['constraint_component']=int(key)
    agreed=[g for g in groups if g['unique']]
    cameras,relations=robust_partition([g['rows']for g in agreed],chain,by_camera)
    owner={}
    for g in groups:
        g['previous_id']=g['chain']
    for g,key in zip(agreed,relations,strict=True):
        if not key:
            raise ArithmeticError('交会未得到任何机位的关系')
        group_id,previous=owner.setdefault(key,(min(g['rows']),g['chain']))
        if previous!=g['chain']:
            raise ArithmeticError('删除单机边反而合并了原有不同时间组')
        g['chain']=group_id
        g['without_camera']=dict(zip(cameras,key,strict=True))
    # 单时刻的共视能测三维，不能单独证明跨时身份。两类量分别保留。
    times=defaultdict(list)
    for f in frames:
        for g in source[f]['groups']:
            if g['unique']:
                times[g['chain']].append(f)
    for f in frames:
        for g in source[f]['groups']:
            t=times[g['chain']]if g['unique']else []
            if len(set(t))!=len(t):
                raise ArithmeticError('同一身份出现同帧多组三维节点')
            g['direct_epochs']=t
            g['confirmed_id']=g['chain']if len(t)>1 else None
    return source,chain
