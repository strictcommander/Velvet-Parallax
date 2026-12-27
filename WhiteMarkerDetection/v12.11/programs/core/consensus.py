"""根据同机同时唯一且跨机证据数最多的全部分组，取共同的指认。"""
from collections import defaultdict

def forced_pairs(active,claims):
    # 每条证据对应某个其他时刻的一对观测。不得输入待评分时刻的距离或编号。
    edges=tuple(sorted((a,b,len(fr))for (a,b),fr in claims.items()))
    if not edges or any(i==j or not weight for i,j,weight in edges):
        raise ValueError('需要非空的跨侧证据')
    nodes=tuple(sorted({t for x,y,n in edges for t in (x,y)}))
    # 合并约束只含时刻和观测侧。任何两个同侧同时刻的观测互斥。
    forbidden=set()
    occupied=defaultdict(list)
    for n in nodes:
        if not active[n]:
            raise ValueError('观测链没有支持时刻')
        for slot in sorted(active[n]):
            for a in occupied[slot]:
                forbidden.add((a,n))
            occupied[slot].append(n)
    if not forbidden:
        raise ValueError('只接受矛盾连通分量')
    forbidden=tuple(sorted(forbidden))
    # 找到一条连接互斥节点的路径。任何可行分组都必须切断路径中的至少一边。
    best=sum(n for _,_,n in edges)+1
    agree=None
    visited=set()
    count=0
    stack=[(0,0)]
    while stack:
        deleted,loss=stack.pop()
        if loss>best or deleted in visited:
            continue
        visited.add(deleted)
        graph=defaultdict(list)
        for h,(a,b,w) in enumerate(edges):
            if not (deleted>>h)&1:
                graph[a].append((b,h))
                graph[b].append((a,h))
        component={}
        parent={}
        for start in nodes:
            if start in component:
                continue
            component[start]=start
            queue=[start]
            for i in queue:
                for j,e in graph[i]:
                    if j not in component:
                        component[j]=start
                        parent[j]=(i,e)
                        queue.append(j)
        conflict=next(((a,b)for a,b in forbidden if component[a]==component[b]),None)
        if conflict is None:
            pairs={(a,b)for a in nodes for b in nodes if a<b and component[a]==component[b]}
            if loss<best:
                agree=pairs
                best=loss
                count=1
            elif loss==best:
                agree.intersection_update(pairs)
                count+=1
            continue
        a,b=conflict
        path=set()
        # 树上两段到根路径的对称差就是两点间路径。
        for t in (a,b):
            while t in parent:
                t,e=parent[t]
                path.symmetric_difference_update((e,))
        if not path:
            raise ArithmeticError('冲突未能定位')
        for e in sorted(path,key=lambda i:(edges[i][2],i),reverse=True):
            cost=loss+edges[e][2]
            if cost<=best:
                stack.append((deleted|(1<<e),cost))
    if agree is None or count<=0:
        raise ArithmeticError('没有得到冲突分量的最优划分')
    # 必须是所有最优划分共同支持的连通关系。代价严格为正，最优划分无内部冗余切边。
    return agree,best,count
