"""接收任意数量的亮孔。几何证据来自同一时刻的独立像点和独立测站。"""
import itertools
import numpy as np
from field_calibration import points_by_camera,project,distortion,extrinsics,centers
from camera_geometry import Optic,verify_lens
from stereo import intersect,directional

def rows_to_obs(groups,data,n):
 obs=np.full((len(groups),n,2),np.nan)
 for i,g in enumerate(groups):
  for j in g:
   c=data[j]['camera']
   if np.isfinite(obs[i,c]).any():raise ValueError('同机多点占用同一物点')
   obs[i,c]=data[j]['point']
 return obs
def group_positions(groups,data,T,P):
    obs=rows_to_obs(groups,data,len(P))
    info=np.full((*obs.shape[:2],2,2),np.nan)
    for i,g in enumerate(groups):
        for j in g:
            item=data[j]
            info[i,item['camera']]=item['precision']
    return directional(obs,T,P,info)

def pair_candidates(data,T,P,gate):
 # 以原始静态相机为出发点。宽的角容差只影响计算量，最终以原图重投影为准。
 C=centers(T);idx=[];rays=[]
 camera=np.array([r['camera']for r in data],dtype=np.intp)
 xy=points_by_camera(np.array([r['point']for r in data],float).reshape(-1,2),P,camera)
 for c in range(len(P)):
  ids=np.flatnonzero(camera==c)
  idx.append(ids.tolist());rays.append(np.column_stack((xy[ids],np.ones(len(ids)))))
 pairs=[]
 for a,b in itertools.combinations(range(len(P)),2):
  r,s=rays[a],rays[b]
  if len(r)==0 or len(s)==0:continue
  baseline=C[b]-C[a]
  E=np.cross((T[b,:,:3]@(-baseline))[:,None],T[b,:,:3]@T[a,:,:3].T,axis=0)
  l=r@E.T;m=s@E
  bounds=np.linalg.norm(l[:,:2],axis=1)[:,None]/P[b,0]+np.linalg.norm(m[:,:2],axis=1)[None,:]/P[a,0]
  i,j=np.nonzero(np.abs(l@s.T)<=2*gate*bounds)
  if not len(i):continue
  Ra=r[i]@T[a,:,:3];Rb=s[j]@T[b,:,:3]
  Ra/=np.linalg.norm(Ra,axis=1)[:,None];Rb/=np.linalg.norm(Rb,axis=1)[:,None]
  cos=(Ra*Rb).sum(1)
  pos=(Ra@baseline>cos*(Rb@baseline))&(cos*(Ra@baseline)>Rb@baseline)&(np.abs(cos)<1)
  pairs.extend((idx[a][u],idx[b][v]) for u,v in zip(i[pos],j[pos]))
 return pairs
def match_shapes(groups,data,T,P):
 # 亮圆的两个投影直径向量由原图椭圆给出。将其以相机投影微分的最小范数逆映回视线法平面。
 # 圆所在平面总有一条直径平行该法平面。恢复后最大奇异值等于物理直径，两个投影在极面法向上的宽度也相同。
 if not groups:return [],[]
 p=np.array(groups);q=np.array([a['camera'] for a in data])[p]
 z=np.array([a['ellipse'] for a in data])[p]
 obs=rows_to_obs(groups,data,len(P))
 X,e,status=intersect(obs,T,P)
 good=status=='成功'
 if not good.any():return [],[(a,b,s) for (a,b),s in zip(groups,status)]
 absent=[(i,j,str(t)) for (i,j),t in zip(groups,status) if t!='成功']
 X=X[good];q=q[good];z=z[good];p=p[good]
 g=np.nanmax(e[good],axis=1)
 C=centers(T)[q]
 D=X[:,None,:]-C
 plane=np.cross(D[:,0],D[:,1])
 plane/=np.linalg.norm(plane,axis=1)[:,None]
 R=T[q,:,:3]
 _,J,_=distortion((R@D[...,None])[...,0],P[q],True,lens_jac=False)
 inv=np.linalg.pinv(J@R)
 a=np.deg2rad(z[...,2]);u=np.cos(a);v=np.sin(a)
 E=np.stack((u,-v,v,u),axis=-1).reshape(*u.shape,2,2)*z[...,None,:2]
 lift=inv@E
 radius=np.linalg.svd(lift,compute_uv=False)[...,0]
 normal=np.linalg.norm(np.einsum('ni,ncik->nck',plane,lift),axis=-1)
 pix=np.linalg.svd(inv,compute_uv=False)[...,0]
 rms=np.array([r['rms'] for r in data])[p]
 # 一个端点的误差尺度取原图拟合残差与像素采样间距中较大者，两端、两视角按保守上界相加。
 width_bound=2*np.sum(pix*np.maximum(1.,rms),axis=1)
 d1=np.abs(np.diff(radius,axis=1).ravel())/width_bound
 d2=np.abs(np.diff(normal,axis=1).ravel())/width_bound
 if not np.isfinite([g,d1,d2]).all():raise ArithmeticError('同一亮孔切平面几何退化')
 return [(int(i),int(j),float(t),float(d),float(n)) for (i,j),t,d,n in zip(p,g,d1,d2)],absent
def geometric_edges(data,T,P,gate):
 return match_shapes(pair_candidates(data,T,P,gate),data,T,P)

def components(ids,edges,gate):
 adj={v:set()for v in ids}
 for i,j,e in edges:
  if e<=gate and i in ids and j in ids:
   adj[i].add(j);adj[j].add(i)
 seen=set()
 for v in sorted(ids):
  if v in seen:continue
  todo=[v];block=set()
  while todo:
   k=todo.pop()
   if k in block:continue
   block.add(k)
   todo.extend(adj[k]-block)
  seen.update(block)
  closed=all(len(adj[j])==len(block)-1 for j in block)
  yield tuple(sorted(block)),closed

def track_scale(metadata,edges,rows,indices,nanchor):
    # 不跨开发时段断点。相邻两组有至少两条同机边并且互为唯一才相连。
    from collections import Counter
    from math import lcm
    use={int(row):(i,c)for i,group in enumerate(rows)for c,row in enumerate(group)if row>=0}
    if not len(rows) or len(use)!=np.count_nonzero(rows>=0):
        raise ValueError('校准来源为空或同一像点重复参加标定')
    pairs={}
    for a,b in edges:
        if a not in use or b not in use:continue
        i,c=use[a];j,d=use[b]
        if c!=d or indices[j]!=indices[i]+1:
            raise ValueError('连续关系必须来自同机的相邻时刻')
        pairs.setdefault((i,j),set()).add(c)
    links=[(i,j)for (i,j),cams in pairs.items()if len(cams)>=2]
    start=Counter(a for a,b in links)
    end=Counter(b for a,b in links)
    ids=list(range(len(rows)))
    for i,j in sorted(links,key=lambda p:indices[p[0]]):
        if start[i]==1 and end[j]==1:ids[j]=ids[i]
    counts=Counter(ids)
    unit=lcm(*set(counts.values()))
    n=len(rows)
    mass=[unit*len(counts)]*nanchor+[unit*n//counts[i] for i in ids]
    if sum(mass)!=unit*len(counts)*(nanchor+n):
        raise ArithmeticError('尺度权重相加后与原始总权重不符')
    ratio=np.asarray(metadata['energy_px2'])/np.asarray(metadata['chi2_median'])
    if len(ratio)!=len(mass) or not np.isfinite(ratio).all() or (ratio<0).any():
        raise ArithmeticError('能量记录与轨迹不一致')
    order=np.argsort(ratio)
    sum_mass=sum(mass)
    s=0
    for p,i in enumerate(order):
        s+=mass[i]
        if 2*s>=sum_mass:
            v=ratio[i]if 2*s>sum_mass else .5*(ratio[i]+ratio[order[p+1]])
            break
    if not np.isfinite(v) or v<=0:raise ArithmeticError('按轨迹计的中位能量无效')
    return dict(scale_px=float(np.sqrt(v)),independent_group_scale_px=metadata['scale_px'],
                tracks=len(counts),max_length=max(counts.values()),anchor_groups=int(nanchor),
                track_root=ids,track_length=[counts[k] for k in ids])

class DirectionalOptic(Optic):
    """第二轮标定在每个像点的两个方向上采用不同曲率，锚点保持原度量。"""
    def directions(self,anchors,first,scale,information):
        count=int(np.isfinite(anchors[...,0]).sum())
        if information.shape!=(len(self.obs)-count,2,2) or not np.isfinite(information).all():
            raise ValueError('训练像点缺少方向证据')
        if not np.array_equal(information,information.swapaxes(1,2)) or np.any(np.linalg.eigvalsh(information)<=0.):
            raise ArithmeticError('训练像点方向矩阵须对称正定')
        metric=2*information/np.trace(information,axis1=1,axis2=2)[:,None,None]
        field=np.repeat(np.eye(2)[None],count,axis=0)
        self.L=np.linalg.cholesky(np.concatenate([field,metric])).transpose(0,2,1)
        self.initial=first
        self.delta=scale
        return dict(raw_information=information.tolist(),metric=metric.tolist(),derivative=self.verify())

    def evaluate(self,state,derivative):
        values=super().evaluate(state,derivative)
        if not derivative:
            return (self.L@values[:,:,None])[:,:,0]
        e,G,Y=values
        return (self.L@e[:,:,None])[:,:,0],self.L@G,self.L@Y


def solve_optic(T,P,anchors,moving,obs,sizes,links,rows,ids,information,*,frame_count,held):
 free=Optic(T,P,np.concatenate([anchors,obs]),tuple(moving))
 derivative=free.verify()
 first_trace=[]
 first,first_gradient,first_condition=free.solve(first_trace)
 scale=free.refine_scale(first)
 scale.update(track_scale(scale,links,rows,ids,len(anchors)))
 second=DirectionalOptic(T,P,np.concatenate([anchors,obs]),tuple(moving))
 directions=second.directions(anchors,first,scale['scale_px'],information)
 scale.update(first_iterations=len(first_trace),first_gradient=float(first_gradient),
              first_condition=float(first_condition))
 trace=[]
 (r,c,p,x),gradient,condition=second.solve(trace)
 from w28_blocks import compute,portable
 blocks=portable(compute(second,(r,c,p,x),ids,frame_count,held))
 T1=extrinsics(np.asarray(r,float),np.asarray(c,float))
 P1=np.asarray(p,float)
 verify_lens(P1,sizes)
 d=project(np.asarray(x,float),T1,P1)[0]-np.concatenate([anchors,obs])
 error=np.linalg.norm(d,axis=-1)
 def stats(z):
  e=z[np.isfinite(z)]
  return dict(n=int(e.size),median=float(np.median(e)),p95=float(np.quantile(e,.95)),max=float(e.max()))
 return T1,P1,blocks,dict(directional=directions,residual_scale=scale,derivative=float(derivative),iterations=len(trace),gradient=float(gradient),condition=float(condition),anchors=stats(error[:len(anchors)]),disks=stats(error[len(anchors):]),dc_mm=(1000*(centers(T1)-centers(T))).tolist())

def simultaneous(data,T,P,gate,minimum=2,*,calibration,record=None):
    # 只接受完全相连、与其他候选无交叉的几何组。既不按最近距离硬选，也不按固定数量选。
    edges,failed=geometric_edges(data,T,P,gate)
    pairs=[(a,b,d) for a,b,d,x,y in edges if max(x,y)<=1.]
    candidate=[]
    state=['缺少同圆双目证据']*len(data)
    for group,closed in components(set(range(len(data))),pairs,gate):
        if not closed:
            for j in group:
                state[j]='几何对应不唯一'
        elif len(group)>=minimum:
            candidate.append(group)
        elif len(group)>=2:
            for j in group:
                state[j]='不足相机校准所需视角'
    if record is not None and (calibration or minimum != 2 or gate != 1.):
        raise ValueError('标定或异门限求解不提供身份初轮证据')
    accepted=[]
    if candidate:
        if calibration:
            X,d,status=intersect(rows_to_obs(candidate,data,len(P)),T,P)
        else:
            X,d,status=group_positions(candidate,data,T,P)
        for i,g in enumerate(candidate):
            if status[i]!='成功':
                why=str(status[i])
            elif np.nanmax(d[i])>gate:
                why='联合交会残差超出范围'
            else:
                why='已交会'
                accepted.append(dict(nodes=g,xyz=X[i],errors=d[i]))
            for j in g:
                state[j]=why
    if record is not None:
        # 保留完整假设和原样求解批次，先于任何跨时、投影和定名操作。
        record(edges, candidate, (X,d,status) if candidate else ())
    return accepted,state,dict(hypotheses=len(edges)+len(failed),infeasible=len(failed),
        shape_compatible=sum(err<=gate for _,_,err in pairs),
        conflict=state.count('几何对应不唯一'),accepted=len(accepted))

def project_held(records,T,P,c):
    # 相机 c 不在对应搜索、圆形检验或交会中。逐组投影时才使用该机的固定模型。
    result=[]
    for group in records:
        X=group['xyz']
        v=T[c,:,:3]@X+T[c,:,3]
        y=distortion(v,P[c]) if v[2]>0 else None
        result.append((group['nodes'],None if y is None else y.tolist(),X.tolist()))
    return result
