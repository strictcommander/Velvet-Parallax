"""用同机同帧和同一时刻的组互斥条件，求所有极大相容解释共同接受的交会。"""
from collections import defaultdict,deque


def common_groups(occupancy,claims):
    """每个假设是一组单机链与该组三维观测时刻。几何组本身始终保留。"""
    if not claims:
        raise ValueError('需要至少一条交会')
    # 二部图中负数节点代表交会组，非负节点代表按原测量行号命名的单机链。
    sites={}
    graph=defaultdict(list)
    for j,(frame,nodes) in enumerate(claims):
        name=-1-j
        sites[name]={(frame,-1)}
        if len(nodes)<2 or len(nodes)!=len(set(nodes)):
            raise ValueError('交会必须由不同机位的单机链组成')
        for v in nodes:
            if v<0 or not occupancy[v]:
                raise ValueError('链号或可见时刻无效')
            graph[v].append(name)
            graph[name].append(v)
            sites[v]=occupancy[v]
    n=len(claims)
    all_on=(1<<n)-1

    def witness(state):
        # 同一连通分量内的两次占用构成反例。连接它们的树路径上必有一组不能同时成立。
        marks={}
        for seed in graph:
            if seed<0 or seed in marks:
                continue
            marks[seed]=0
            queue=deque([seed])
            owner={}
            while queue:
                u=queue.popleft()
                for slot in sorted(sites[u]):
                    if slot in owner:
                        a,b=u,owner[slot]
                        # 两个根路径的公共部分可以包含交会节点，须保留分叉点本身。
                        path=marks[a]|marks[b]
                        if not path:
                            raise ArithmeticError('空冲突路径')
                        return path
                    owner[slot]=u
                for v in graph[u]:
                    if v in marks:
                        continue
                    bit=1<<(-1-v)if v<0 else 0
                    if bit and not state&bit:
                        continue
                    marks[v]=marks[u]|bit
                    queue.append(v)
        return 0

    def bits(s):
        while s:
            b=s&-s
            yield b
            s-=b

    stack=[all_on]
    seen=set()
    solutions=[]
    common=all_on
    while stack:
        state=stack.pop()
        if state in seen:
            continue
        seen.add(state)
        # 已满足的更大解释严格包含它时，该分支不可能产生新的极大解释。
        if any((state&~other)==0 for other in solutions):
            continue
        bad=witness(state)
        if bad:
            stack.extend(state^b for b in bits(bad))
        elif all(witness(state|b)for b in bits(all_on^state)):
            solutions.append(state)
            common&=state
    if not solutions or witness(common):
        raise ArithmeticError('相容解释缺失或共同关系自相矛盾')
    return tuple(bool(common&(1<<j)) for j in range(n)),sorted(solutions)
