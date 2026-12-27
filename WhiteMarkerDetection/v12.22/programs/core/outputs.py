"""保存每条二维、三维和相邻证据。索引从零开始，-1 表示没有可确认的对应。"""
import csv
import json
import numpy as np
from calibration_io import save
from linkage import temporal_graph
from backing import COMPATIBLE

def table(path,header,entries):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        for row in entries:
            if len(row)!=len(header):
                raise ArithmeticError('结果表列数错误')
            w.writerow(row)

def export(out,frames,cams,ticks,held,T,P,detections,stereo,states,links,temporal,plate):
    c=len(cams)
    rows=[r for group in detections for r in group]
    if [r['row'] for r in rows]!=list(range(len(rows))):
        raise ArithmeticError('测量序号不连续')
    groups=[g for layer in stereo for g in layer]
    group_index,track_index,tracks,arcs=temporal_graph(detections,stereo,links,held)
    n=len(rows)
    row_id=np.arange(n)
    by_f=np.array([r['frame'] for r in rows],dtype=np.int64)-frames[0]
    by_c=np.array([r['camera'] for r in rows],dtype=np.int64)
    local=np.array([r['index'] for r in rows],dtype=np.int64)
    xy=np.array([r['point'] for r in rows],dtype=float).reshape(-1,2)
    ellipse=np.array([r['ellipse'] for r in rows],dtype=float).reshape(-1,3)
    diam=ellipse[:,:2]
    status=np.array([s for v in states for s in v])
    gidx=np.array([group_index[k] for k in row_id],dtype=np.int64)
    tid=np.array([track_index.get(k,-1) for k in row_id],dtype=np.int64)
    residual=np.full(n,np.nan)
    m=len(groups)
    xyz=np.full((m,3),np.nan)
    gtime=np.full(m,-1,dtype=np.int64)
    gcount=np.zeros(m,dtype=np.int64)
    gtrack=np.full(m,-1,dtype=np.int64)
    moving=np.array([bool(t['moving_cameras']) for t in tracks],bool)
    for j,g in enumerate(groups):
        members=g['rows']
        if j!=g['group'] or len(set(by_c[members]))<2 or len(set(tid[members]))!=1 or len(set(by_f[members]))!=1:
            raise ArithmeticError('空间组与测量不一致')
        gtime[j]=by_f[members[0]]
        gcount[j]=len(members)
        gtrack[j]=tid[members[0]]
        xyz[j]=g['xyz']
        residual[members]=g['errors'][by_c[members]]
    if not np.isfinite(xy).all() or not np.isfinite(xyz).all() or not np.array_equal(np.isfinite(residual),gidx>=0):
        raise ArithmeticError('实测或三维可见性错误')
    # 所有原始求解量均已确定，背板只按同图同候选号附加。未确认不表示无标记。
    support=np.empty(n,dtype=bool)
    reasons=[]
    for k,(r,p) in enumerate(zip(rows,plate,strict=True)):
        if p[:4]!=(k,r['frame'],r['camera'],r['index']) or not isinstance(p[4],bool) or not p[5] or p[4]!=(p[5]==COMPATIBLE):
            raise ArithmeticError('背板证据缺项、顺序或判定不符')
        support[k]=p[4]
        reasons.append(p[5])
    backing_reason=np.asarray(reasons,dtype=str)
    views=np.bincount(gidx[support&(gidx>=0)],minlength=m)
    tier=np.minimum(2,views)
    for j,g in enumerate(groups):
        rr=g['rows']
        if len(set(by_c[rr]))!=len(rr) or int(support[rr].sum())!=views[j]:
            raise ArithmeticError('三维组的单机背板证据重复或遗漏')
    levels=('0','1','2+')
    with (out/'measurements.npz').open('xb') as fp:
        np.savez(fp,frames=frames,cameras=cams,timestamps=ticks,held=held,T=T,P=P,
                 obs=xy,frame_index=by_f,camera_index=by_c,local_index=local,axes=diam,angle_deg=ellipse[:,2],
                 edge_center=np.array([r['edge'][:2] for r in rows]),edge_rms_px=np.array([r['rms'] for r in rows]),
                 group_index=gidx,track_index=tid,error_px=residual,status=status,xyz=xyz,group_frame=gtime,
                 group_views=gcount,group_track=gtrack,track_movement=moving,
                 flow=np.asarray([a[:2] for a in arcs],dtype=np.int64).reshape(-1,2),
                 flow_accepted=np.asarray([a[-1] for a in arcs],bool),
                 backing_supported=support,backing_reason=backing_reason,
                 group_backing_views=views,group_backing_tier=tier)
    def tag(k):
        if k<0:
            return '无连续身份'
        return '投影发生移动' if moving[k] else '未证实移动'
    table(out/'逐图清单.csv',['原帧号','相机','原始时戳','留出','图名','实测数'],
        ((int(f),cam,int(ticks[i,j]),int(held[i]),f'frame_{f:06d}.bmp',int(temporal[i,j]))
            for i,f in enumerate(frames) for j,cam in enumerate(cams)))
    table(out/'逐点跟踪.csv',['测量号','原帧号','相机','原始时戳','本图候选号','原图x_top','原图y_top','短轴像素','长轴像素','角度','交会状态','三维组','连续轨迹','投影变化','交会误差px','黑底白圆背板证据','背板判定依据'],
          ((k,frames[by_f[k]],cams[by_c[k]],ticks[by_f[k],by_c[k]],local[k],*xy[k],*ellipse[k],
            status[k],gidx[k],tid[k],tag(tid[k]),residual[k] if gidx[k]>=0 else '',
            '相容' if support[k] else '未定',backing_reason[k]) for k in row_id))
    table(out/'逐点三维.csv',['三维组','原帧号','相机数','连续轨迹','投影变化','X_m','Y_m','Z_m','来源测量号','最大交会误差px','背板支持相机数','背板证据分层','背板支持测量号'],
          ((j,frames[gtime[j]],gcount[j],gtrack[j],tag(gtrack[j]),*xyz[j],','.join(map(str,g['rows'])),
            float(np.nanmax(g['errors'])),views[j],levels[tier[j]],
            ','.join(str(k) for k in g['rows'] if support[k])) for j,g in enumerate(groups)))
    table(out/'连续身份.csv',['连续轨迹','首帧','末帧','实际帧数','像点数','可测深帧数','投影变化','检出移动机位'],
          ((t['track'],t['first'],t['last'],t['frames'],t['measurements'],t['depth_frames'],tag(t['track']),
            ','.join(cams[j] for j in t['moving_cameras'])) for t in tracks))
    table(out/'相邻证据.csv',['前图测量号','后图测量号','前向归一半径平方','反向归一半径平方','唯一对应'],
          ((a,b,x,y,int(ok)) for a,b,x,y,ok in arcs))
    confirmed=tid>=0
    shifted=np.zeros(n,bool)
    shifted[confirmed]=moving[tid[confirmed]]
    on_group=gtrack>=0
    result=dict(frames=len(frames),held=int(held.sum()),images=int(ticks.size),anonymous=n,depth_groups=len(groups),
                distinct_tracks=len(tracks),tracked=int(confirmed.sum()),untracked=int((~confirmed).sum()),
                tracks_with_displacement=int(moving.sum()),measurements_with_displacement=int(shifted.sum()),
                tracked_groups=int(on_group.sum()),groups_with_displacement=int(moving[gtrack[on_group]].sum()),
                observations_without_depth=int((gidx<0).sum()),unassigned_images=int((temporal==0).sum()),
                frames_without_depth=int(len(frames)-len(set(gtime.tolist()))),
                note='输出包括场地与所有物体的圆形候选。编号只说明观测图上的连续对应，未指定飞机、部位或真值。缺测不插补，单机不测深。')
    why,freq=np.unique(backing_reason,return_counts=True)
    result['backing']=dict(supported=int(support.sum()),undetermined=int((~support).sum()),
        reasons={str(k):int(v) for k,v in zip(why,freq,strict=True)},
        groups={name:int((tier==k).sum()) for k,name in enumerate(levels)},
        definition='同图黑色矩形底板与单个白圆相容，未定项不能解释成非标记。0、1、2+ 只计本时刻直接交会中有背板证据的相机数，2+ 表示至少两台。未参与标定、交会与连续编号。')
    save(out/'summary.json',result)
    return result
