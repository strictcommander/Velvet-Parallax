"""在已知姿态中标定机腹小孔，作为独立的轮廓姿态复核依据。"""
from body import *
from recording import *
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import maximum_filter,gaussian_filter
from build_view import complete
from back_geometry import blind_mask
cv2.setNumThreads(1)
# 体素搜索范围以毫米为单位，x 指向机头，y 指向右翼，z 指向机腹。
LO=np.array([-560,-60,-40])
HI=np.array([350,60,120])
BBOX=np.asarray(list(itertools.product(*zip(LO,HI))))*.001
def dark_blobs(im):
    # 两尺度高斯差求暗斑，二次型极值给出亚像素位置。只取有封闭峰的局部极大值。
    m=im.astype(np.float32)
    q=cv2.GaussianBlur(m,(0,0),6.)-cv2.GaussianBlur(m,(0,0),2.)
    j,i=np.where((q==cv2.dilate(q,np.ones((7,7),'u1')))&(q>=10))
    k=(i>7)&(j>7)&(i<im.shape[1]-8)&(j<im.shape[0]-8)
    i=i[k];j=j[k]
    v=q[j,i]
    dx=(q[j,i+1]-q[j,i-1])/2
    dy=(q[j+1,i]-q[j-1,i])/2
    xx=2*v-q[j,i+1]-q[j,i-1]
    yy=2*v-q[j+1,i]-q[j-1,i]
    xy=(q[j-1,i+1]+q[j+1,i-1]-q[j+1,i+1]-q[j-1,i-1])*.25
    # 各向异性过强时属边缘，沿边的位置不确定。
    det=xx*yy-xy*xy
    use=(xx>0)&(yy>0)&(det>.09*(xx+yy)**2)
    u=(yy[use]*dx[use]-xy[use]*dy[use])/det[use]
    w=(xx[use]*dy[use]-xy[use]*dx[use])/det[use]
    p=np.column_stack([i[use]+u,j[use]+w,v[use]])
    return p[(abs(u)<1)&(abs(w)<1)]
def inspect(work):
    n,c,A,T,P=work
    uv,z=project(rigid(BBOX,A),T,P)
    if min(z[:,c])<=0:raise ValueError('投影无效')
    l,t=np.maximum(np.floor(uv[:,c].min(0)).astype(int)-20,0)
    r,b=np.minimum(np.ceil(uv[:,c].max(0)).astype(int)+20,[4096,3000])
    start=now();t0=time.perf_counter()
    if r-l<=16 or b-t<=16:return n,c,np.empty((0,3)),start,now(),time.perf_counter()-t0
    path=files(CAMS[c],n)
    if path.stat().st_size!=4096*3000+1078:raise ValueError(path)
    arr=np.memmap(path,mode='r',dtype='u1',offset=1078,shape=(3000,4096))[::-1]
    im=np.ascontiguousarray(arr[t:b,l:r])
    x=dark_blobs(im)+[l,t,0.]
    return n,c,x,start,now(),time.perf_counter()-t0
def cases(version):
    d=np.load(complete(version)/'association.npz')
    return [d[k] for k in ['poses','T','P','obs','body']]
def views(A,T):
    front=(centers(T)[None]-A[:,None,:,3])@A[:,:,:3]
    return front[:,:,2]/np.linalg.norm(front,axis=2)
def extract(log,items):
    stamps,rel=ticks()
    rows=[];s=[];d={}
    with ThreadPoolExecutor(4) as pool:
        for n,c,x,a,b,t in pool.map(inspect,items):
            d[n,c]=x
            stamps_i=stamps[n-FIRST,c]
            rows.append([n,CAMS[c],stamps_i,rel[n-FIRST,c],a,b,t,len(x)])
            if len(x):s.append(np.column_stack([np.full(len(x),n),np.full(len(x),c),x]))
            if len(rows)%32==0:
                log.update(completed_images=len(rows));print(now(),len(rows))
    log.update(completed_images=len(rows))
    table(log.art/'机腹原图测量.csv','帧号,相机,采集时间戳,相对时间_秒,处理开始_北京时间,处理结束_北京时间,秒,原始暗斑数量'.split(','),rows)
    np.savez(log.art/'blobs.npz',points=np.vstack(s))
    return d
def votes(A,T,P,measurements):
    # 与机体正交的各截面按毫米采样。计每个体素有多少幅图像提供观测。
    delta=2
    size=(HI-LO)//delta+1
    z=(np.arange(size[2])*delta+LO[2])*.001
    grid=np.zeros(size,np.int32)
    C=centers(T)
    for (n,c),obs in measurements.items():
        if not len(obs):continue
        H=A[n-FIRST]
        p=(C[c]-H[:,3])@H[:,:3]
        K,dist=camera(P[c])
        uv=cv2.undistortPoints(obs[:,:2].copy(),K,dist).reshape(-1,2)
        rays=np.column_stack([uv,np.ones(len(uv))])@T[c,:,:3]@H[:,:3]
        valid=abs(rays[:,2])>.1
        r=rays[valid]
        ray=r/r[:,2,None]
        locations=p+ray[:,None]*(z-p[2])[:,None]
        u=np.rint((1000*locations.reshape(-1,3)-LO)/delta).astype(int)
        u=u[np.all((u>=0)&(u<size),axis=1)]
        grid[tuple(u.T)]+=1
    v=gaussian_filter(grid.astype(float),sigma=1.)
    m=(maximum_filter(v,size=7)==v)
    idx=np.column_stack(np.where(m))
    score=v[tuple(idx.T)]
    ids=np.argsort(-score)
    use=ids[:40]
    return (idx[use]*delta+LO)*.001,score[use]
def link(track,A,T,P,X,limit):
    dist=[];key=[];points=[]
    for (n,c),obs in track.items():
        if not len(obs):continue
        uv=project(rigid(X,A[n-FIRST]),T,P)[0][:,c]
        e=np.linalg.norm(uv[:,None]-obs[None,:,:2],axis=-1)
        near=e<limit
        i,j=np.nonzero(near&(near.sum(0)==1)&(near.sum(1,keepdims=True)==1))
        key.extend([(n,c,k) for k in i])
        points.extend(obs[j,:2])
        dist.extend(e[i,j])
    return np.asarray(key,int).reshape(-1,3),np.array(points).reshape(-1,2),np.asarray(dist)
def optimize_point(n,c,uv,A,T,P,x):
    h=A[n-FIRST]
    r=T[c,:,:3]@h[:,:,:3]
    t=np.einsum('nij,nj->ni',T[c,:,:3],h[:,:,3])+T[c,:,3]
    p=P[c]
    def objective(X):
        y=r@X+t
        a=y[:,:2]/y[:,2,None]
        r2=(a*a).sum(1)
        scale=p[:,0]*(1+r2*(p[:,3]+r2*p[:,4]))
        return (a*scale[:,None]+p[:,1:3]-uv).ravel()
    result=least_squares(objective,x,loss='soft_l1',f_scale=1.)
    if not result.success:raise ValueError(result.message)
    return result.x,np.linalg.cond(result.jac)
def calibrate(A,T,P,measurements):
    X,score=votes(A,T,P,measurements)
    for radius in [8.,5.,4.]:
        keys,y,dist=link(measurements,A,T,P,X,radius)
        out=[];quality=[]
        for k,p in enumerate(X):
            ok=keys[:,2]==k
            if ok.sum()<10:continue
            n,c=keys[ok,:2].T
            pt,cond=optimize_point(n,c,y[ok],A,T,P,p)
            if cond>10:continue
            out.append(pt)
            quality.append([int(ok.sum()),len(np.unique(c)),round(cond,2),round(float(np.median(dist[ok])),3)])
        X=np.array(out)
        if not len(out):raise ValueError('无可三角化的机腹小孔')
    print('centres',len(X))
    for x,q in zip(X[:22],quality):print((x*1000).round(1),q)
    return X,quality
def train(version):
    A,T,P,y,X=cases(version)
    viewed=np.isfinite(y[...,0]).any(2).sum(1)
    controls=blind_mask()|validation_frames()
    angle=views(A,T)
    good=(~controls)&(viewed>1)&np.isfinite(A[:,0,0])
    n,c=np.where((angle>.30)&good[:,None])
    jobs=[(int(k+FIRST),int(j),A[k],T,P) for k,j in zip(n,c)]
    print('train',len(jobs));print('orient',[(t,int(((angle>t)&good[:,None]).sum())) for t in (.15,.3,.5)])
    with Session('fuselage','机腹暗斑标定',len(jobs),'calibration') as log:
        save(log.out/'configuration.json',dict(version=version,control_frames=FRAMES[controls].tolist(),minimum_cosine=.30))
        with log.stage('detect'):data=extract(log,jobs)
        with log.stage('calibrate'):
            X,q=calibrate(A,T,P,data)
            np.savez(log.art/'model.npz',X=X,quality=np.array(q),T=T,P=P)
            log.update(export_complete=True)

def support(axis,pose,T,P,c,q):
    # 同一个搜索范围内必须一对一，保留对应数、全部尝试次数和匹配距离。
    uv,_=project(rigid(axis,pose),T,P)
    u=uv[:,c]
    ok=(u[:,0]>24)&(u[:,1]>24)&(u[:,0]<4072)&(u[:,1]<2976)
    out=[]
    for h,(x,y) in enumerate([(0,0),(16,0),(-16,0),(0,16),(0,-16)]):
        dist=np.linalg.norm((u+[x,y])[:,None]-q[None,:,:2],axis=2)
        close=(dist<6.)&ok[:,None]
        i,j=np.where(close&(close.sum(0)==1)&(close.sum(1,keepdims=True)==1))
        out.append((int(ok.sum()),i,j,dist[i,j],q[j,:2]-u[i]))
    return out
def check(version,model,geometry=None):
    A,T,P,obs,body=cases(version)
    trained=np.load(model)
    for name,x in [('T',T),('P',P)]:np.testing.assert_array_equal(trained[name],x)
    X=trained['X']
    if geometry is None:
        # 标定时排除了这五个连续时间段，以及原有的保留块。
        target=blind_mask()&np.isfinite(A[:,0,0])
        prefix='control'
    else:
        d=np.load(geometry)
        for key,x in [('T',T),('P',P),('body',body)]:np.testing.assert_array_equal(d[key],x)
        target=d['valid'].astype(bool)
        if np.any(target&np.isfinite(A[:,0,0])):raise ValueError('应使用独立背面帧')
        A=d['poses']
        prefix='reverse'
    n,c=np.where((views(A,T)>.30)&target[:,None])
    jobs=[(int(k+FIRST),int(j),A[k],T,P) for k,j in zip(n,c)]
    if not jobs:raise ValueError('没有对应视角')
    with Session('fuselage_check','机腹独立支持',len(jobs),prefix) as log:
        save(log.out/'configuration.json',dict(version=version,model=str(model),geometry=str(geometry),frames=FRAMES[target].tolist(),
            protocol='同一相机同一帧内六像素半径内唯一暗斑配对。负对照将坐标平移正负16像素。计所有尝试和匹配数。'))
        with log.stage('detect'):data=extract(log,jobs)
        with log.stage('evaluate'):
            matched=np.zeros((len(FRAMES),4,5),int)
            trials=np.zeros((len(FRAMES),4),int)
            residual=[];rows=[];features=[]
            for (n,c),q in data.items():
                i=n-FIRST
                for h,(attempts,k,j,e,delta) in enumerate(support(X,A[i],T,P,c,q)):
                    matched[i,c,h]=len(k)
                    trials[i,c]=attempts
                    if h==0:
                        residual.extend(e)
                        for a,b,r,shift in zip(k,j,e,delta):
                            features.append([n,CAMS[c],a,*q[b,:2],*shift,r])
                rows.append([n,CAMS[c],trials[i,c],*matched[i,c]])
            totals=matched.sum((0,1))
            count=matched[:,:,0].sum(1)
            cameras=(matched[:,:,0]>0).sum(1)
            result=dict(frames=int(target.sum()),shown=int((trials.sum(1)>0).sum()),groups_with_support=int((count>0).sum()),
                groups_at_least_two_cameras=int((cameras>=2).sum()),at_least_five=int((count>=5).sum()),
                control_mean=float(totals[1:].mean()),total_matches=int(totals[0]),trials=int(trials.sum()),comparison_counts=totals.tolist(),
                conditional_distances=stats(np.array(residual)),spatial_points=len(X),
                note='用于检验姿态投影能否命中真实暗斑。背面暗斑不计作上表面白点，距离是6像素条件下的统计，不等同于真实定位误差。')
            save(log.out/'check_complete.json',result)
            np.savez(log.art/'support.npz',matches=matched,trials=trials,mask=target)
            table(log.art/'暗斑证据.csv','帧号,相机,投影数,实际位置命中,X加16,X减16,Y加16,Y减16'.split(','),rows)
            table(log.art/'暗斑对应.csv','帧号,相机,特征编号,x,y,水平差_px,垂直差_px,距离_px'.split(','),features)
            log.update(export_complete=True)
        print(result)
if __name__=='__main__':
    if sys.argv[1]=='train':train(sys.argv[2])
    elif sys.argv[1]=='check':check(sys.argv[2],Path(sys.argv[3]),*(Path(x) for x in sys.argv[4:]))
    else:raise ValueError('指定 train 或 check')
