"""相邻帧物点关联。空间交会是独立观测，同名只由连续原图提供，不跨越缺口。"""
from collections import defaultdict
import numpy as np

def temporal_graph(rows,stereo,links,held):
    # 一个节点代表某一时刻的一组已交会观测，或一个未能交会的本机观测。
    nodes=[]
    obs_node={}
    group_for={}
    sequence=[]
    for i,(frame,measured) in enumerate(zip(rows,stereo,strict=True)):
        groups=[]
        def push(ids,group):
            index=len(nodes)
            members=[frame[k] for k in ids]
            if len({r['camera'] for r in members})!=len(members):
                raise ArithmeticError('同一物点重复占用机位')
            for row in members:
                key=row['row']
                if key in obs_node:
                    raise ArithmeticError('同一原图实测分配多次')
                obs_node[key]=index
                group_for[key]=group
            nodes.append((i,members))
            groups.append(index)
        for entry in measured:
            push(entry['nodes'],entry['group'])
        for j,item in enumerate(frame):
            if item['row'] not in obs_node:
                push([j],-1)
        sequence.append(groups)
    out={};back={};arcs=[]
    for i,edges in enumerate(links):
        if edges and (i==0 or held[i-1]!=held[i]):
            raise ArithmeticError('光流跨出允许时段')
        left=defaultdict(set)
        right=defaultdict(set)
        items=defaultdict(list)
        for a,b,fx,rx in edges:
            x,y=obs_node[a],obs_node[b]
            if nodes[x][0]!=i-1 or nodes[y][0]!=i:
                raise ArithmeticError('光流跨越帧')
            left[x].add(y)
            right[y].add(x)
            items[x,y].append((a,b,fx,rx))
        for (x,y),witness in items.items():
            # 所有能互证的相邻观测必须同时支持唯一前项和后项；多种解释时不选择其中之一。
            unique=len(left[x])==1 and len(right[y])==1
            if unique:
                if x in out or y in back:
                    raise ArithmeticError('关联一对多')
                out[x]=y
                back[y]=x
            for a,b,fx,rx in witness:
                arcs.append((a,b,fx,rx,unique))
    tracks=[]
    owner={}
    for start in range(len(nodes)):
        if start in back or start not in out:
            continue
        cur=start
        points=[]
        while True:
            j,members=nodes[cur]
            points.extend(members)
            if cur not in out:
                break
            cur=out[cur]
        ids=[item['row'] for item in points]
        if len(ids)!=len(set(ids)) or any(k in owner for k in ids):
            raise ArithmeticError('实测点重复进入多条链')
        # 同一机位的圆斑包围盒若没有共同位置，静止投影解释不成立。
        # 此项仅描述观测变化。不会删去静止、未知归属或缺少深度的实测。
        by_camera=defaultdict(list)
        for item in points:
            a,b,theta=item['ellipse']
            u,v=np.cos(np.deg2rad(theta)),np.sin(np.deg2rad(theta))
            extent=.5*np.hypot(np.array([a*u,a*v]),np.array([b*v,b*u]))
            center=np.asarray(item['edge'][:2])
            by_camera[item['camera']].append([center-extent,center+extent])
        movement=[]
        for camera,boxes in by_camera.items():
            blocks=np.array(boxes)
            if np.any(blocks[:,0].max(0)>blocks[:,1].min(0)):
                movement.append(camera)
        track=len(tracks)
        owner.update({k:track for k in ids})
        distance={group_for[k] for k in ids if group_for[k]>=0}
        tracks.append(dict(track=track,first=points[0]['frame'],last=points[-1]['frame'],
                           frames=points[-1]['frame']-points[0]['frame']+1,measurements=len(ids),
                           depth_frames=len(distance),moving_cameras=sorted(movement),members=ids))
    return group_for,owner,tracks,arcs
