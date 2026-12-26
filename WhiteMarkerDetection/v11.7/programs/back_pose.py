"""每帧的背面边线独立测量。保留块中的白点姿态只在记录落盘后读取作对照。"""
from back_edges import *
def pack(shape,n=22):
    a=np.load(shape)
    points=samples(a['lines'],n)
    return points,a['inner'],float(a['half_depth'])
def frontier(points,inside,h,A,center):
    # 机体系内，每条边与光心确定一个平面。轮廓外侧和实体内部参考点位于平面两侧。
    # 两个表面都沿机体 z 轴离中心线 h，选中当前机位可见的实体外缘，再用完整镜头模型投影。
    view=(center-A[:,3])@A[:,:3]
    tangent=points[:,-1]-points[:,0]
    normal=np.cross(view-points[:,0],tangent)
    inner=(normal*(inside-points[:,0])).sum(1)
    if np.any(inner==0.):
        raise ArithmeticError('实体轮廓内外方向不可判定')
    side=-np.sign(normal[:,2]*inner)
    surface=points.copy()
    surface[:,:,2]+=h*side[:,None]
    return surface


def observe(im,A,t,p,points,inside,h,radius,blur):
    center=-t[:,:3].T@t[:,3]
    z=frontier(points,inside,h,A,center).reshape(-1,3)
    uv,J=view_jac(z,A,t,p)
    coordinates=uv.reshape(*points.shape[:2],2)
    anchors=proj(under(inside,A),t,p)
    nrm,ds=normals(coordinates,anchors)
    raw,valid=extract(im,coordinates,nrm,radius)
    slope=intensity_slope(raw,blur)
    peaks=peak_data(slope)
    keep=valid.reshape(-1)[peaks[0]]
    data=[u[keep] for u in peaks]
    # 将真实峰强度另存，折算信息量时考虑投影边缘的几何误差与梯度噪声两项。
    a=data[2].astype(float)
    q=a*a/(a*a+4.**2)
    return uv,nrm.reshape(-1,2),J,(data[0],data[1],q),a
def prepare(fields):
    # 视角内的法向、导数和灰度峰由当前原图与初始姿态固定，步长更新时只重选最强峰。
    cams=np.asarray(list(fields))
    uv,norm,jac,peaks,_=zip(*fields.values())
    n=len(uv[0]);views=len(cams)
    if not np.array_equal(cams,np.arange(4)):
        raise ArithmeticError('每次轮廓拟合必须接收原序四个机位')
    U=np.concatenate(uv)
    N=np.concatenate(norm)
    H=(N[:,None,:]@np.concatenate(jac))[:,0,:]
    rows,u,a=zip(*peaks)
    packed=(np.concatenate([r+c*n for c,r in enumerate(rows)]),np.concatenate(u),np.concatenate(a))
    return H.reshape(views,n,6),packed,U,N

def linearize(plan,d,sigma):
    H,peaks,_,_=plan
    view_count,n,_=H.shape
    expected=(H@d).ravel()
    idx,dist,amp=strongest(peaks,view_count*n,expected,sigma)
    return idx,H.reshape(-1,6)[idx],dist,amp

def irls(plan,sigmas):
    q=np.zeros(6)
    for sigma in sigmas:
        for step_id in range(10):
            ids,J,target,amp=linearize(plan,q,sigma)
            if len(ids)<6:return None
            # 沿用原先的权重和停止条件。
            err=target-J@q
            weight=amp/(1.+(err/sigma)**2)
            A=J.T*weight
            H=A@J
            if np.linalg.matrix_rank(H)<6:return None
            update=np.linalg.solve(H,A@err)
            q+=update
            if np.linalg.norm(update)<1.e-6:break
    return q

def fit_frame(initial,images,T,P,shape):
    points,ref,h=shape
    A=initial.copy()
    start=time.perf_counter()
    for r,blur,scales in [(30,1.45,(7.,4.)),(16,1.,(3.,2.,1.35))]:
        fields={c:observe(im,A,T[c],P[c],points,ref,h,r,blur) for c,im in images.items()}
        d=irls(prepare(fields),scales)
        if d is None:return None
        A=step(A,d)
    fields={c:observe(im,A,T[c],P[c],points,ref,h,15,1.) for c,im in images.items()}
    plan=prepare(fields)
    H,_,U,N=plan
    selected,_,obs,amp=linearize(plan,np.zeros(6),1.75)
    cams,ids=np.divmod(selected,H.shape[1])
    reference=U[selected]
    norm=N[selected]
    bound=(abs(obs)<3.)&(amp>.5)
    group=ids//points.shape[1]
    intensity=np.sqrt((4.**2)*amp/(1.-amp))
    measured=reference+norm*obs[:,None]
    evidence=np.column_stack((cams,group,ids%points.shape[1],reference,norm,obs,amp,intensity,measured,bound))
    coverage=np.bincount(cams[bound]*len(LINES)+group[bound],minlength=4*len(LINES)).reshape(4,-1)
    return A,coverage,evidence,time.perf_counter()-start
def errors(A,B):
    s=delta(A,B)
    return [float(np.linalg.norm(s[3:])*1000.),float(np.degrees(np.linalg.norm(s[:3])))]


def conditioning(A,raw,T,P,shape,C):
    # 每条线整体偏移会让同一条线上的样本相关。以相机和物理边编号分组报告几何信息。
    points,ref,h=shape
    n=points.shape[1]
    labels=raw[:,0].astype(int)*len(LINES)+raw[:,1].astype(int)
    keep=(np.abs(raw[:,7])<3.)&(raw[:,8]>.5)
    # 梯度定位信息按强度饱和，每条实体边共有的误差不靠增加样本数抵消。
    indices=raw[:,1].astype(int)*n+raw[:,2].astype(int)
    m=np.bincount(labels[keep],minlength=4*len(LINES))
    if not np.any(keep):return np.zeros(10)
    B=np.zeros((len(raw),6))
    for cam in np.unique(raw[:,0].astype(int)):
        q=raw[:,0]==cam
        surface=frontier(points,ref,h,A,C[cam])
        _,J=view_jac(surface.reshape(-1,3)[indices[q]],A,T[cam],P[cam])
        B[q]=(raw[q,None,5:7]@J)[:,0,:]
    # 一条完整边总信息量为一个独立单位，部分可见按其长度比例折算。
    H=(B[keep].T*(raw[keep,8]/n))@B[keep]
    values=np.linalg.eigvalsh(H)
    nfull=(m>=n//2).sum()
    ncams=(m.reshape(4,-1).max(1)>=n//2).sum()
    angle=orient(A,C)
    return np.array([values[0],values[-1],np.sum(keep),nfull,ncams,
                     np.median(np.abs(raw[keep,7])),np.sum(raw[keep,8]),np.max(angle),
                     np.count_nonzero((m.reshape(4,-1)[:,:5].max(1)>=n//2)),
                     np.count_nonzero((m.reshape(4,-1)[:,5:].max(1)>=n//2))])


def anchors(begin,end,direction,eligible):
    f=begin-1 if direction==1 else end+1
    q=np.where(eligible&((FRAMES-f)*direction<=0))[0][::direction]
    if len(q)<2:raise ValueError('独立时段缺少两个可用边界帧')
    return q[-2:]
def masks(intervals):
    return np.logical_or.reduce([(FRAMES>=a)&(FRAMES<=b) for a,b in intervals])

def select(path):
    data=np.load(path)
    trial=data['trial']
    forward,reverse=trial
    okay=np.isfinite(trial[:,:,0,0])
    h=len(FRAMES)
    both=okay.all(0)
    discrepancy=np.full((h,2),np.nan)
    for i in np.flatnonzero(both):discrepancy[i]=errors(forward[i],reverse[i])
    shape=data['support']
    majority=shape*2>=int(data['samples_per_edge'])
    wing_cameras=majority[:,:,:,5:].any(-1)
    tail_cameras=majority[:,:,:,:5].any(-1)
    # 有效观测要求主翼和尾翼分别在至少两台相机中有边线获得至少一半采样支持，且法向约束独立。
    eig=data['geometry'][:,:,0]
    rank=eig>data['geometry'][:,:,1]*np.finfo(float).eps*6
    measured=(wing_cameras.sum(2)>=2)&(tail_cameras.sum(2)>=2)&rank
    # 这是双初值的重复性检查，不代表外部真值误差保证。
    repeat=(discrepancy[:,0]<=10.)&(discrepancy[:,1]<=1.)
    valid=both&repeat&measured.all(0)
    candidates=np.full_like(forward,np.nan)
    winner=np.zeros(h,dtype=np.int8)
    scores=data['scores']
    q=np.where(okay,scores,-np.inf).argmax(0)
    chosen=(q,np.arange(h))
    selected=trial[chosen]
    candidates[valid]=selected[valid]
    winner[valid]=np.array([1,-1])[q[valid]]
    support=shape[chosen]
    return dict(frames=FRAMES,T=data['T'],P=data['P'],body=data['body'],poses=candidates,valid=valid,
                forward=forward,reverse=reverse,candidate=selected,candidate_direction=np.where(okay.any(0),np.array([1,-1])[q],0),
                chosen_direction=winner,measured=measured,repeat=repeat,target=data['target'],
                position_difference_mm=discrepancy[:,0],angle_difference_deg=discrepancy[:,1],
                support=support,camera_line_count=majority[chosen].sum(-1),camera_inlier_count=support.sum(-1),
                inlier_count=support.sum((1,2)),candidate_normal_error_px=data['geometry'][chosen][:,5],
                forward_support=shape[0],reverse_support=shape[1],direct_seconds=data['seconds'])
