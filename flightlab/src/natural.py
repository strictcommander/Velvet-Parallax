"""自然纹理的独立姿态试验。不生成不可见的正面标志，不在不相邻的时刻间插值。"""
from recording import *
from body import *
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
# 用两侧能解出正面姿态的帧段建模。留出靠近遮挡区的帧核验。
BLOCKS=[(169,219,360,1,(2,3)),(391,360,219,-1,(0,1)),(648,696,782,1,(2,3)),(834,796,696,-1,(0,1))]
def load_case():
    src=sorted((LAB/'v8.3/results').glob('*/pipeline_complete.json'))[-1].parent/'association.npz'
    d=np.load(src)
    return d['poses'],d['T'],d['P'],d['obs'],d['body']
def pixels(c,n):
    path=files(CAMS[c],int(n))
    if path.stat().st_size!=1078+4096*3000:raise ValueError(path)
    pix=np.memmap(path,dtype=np.uint8,mode='r',offset=1078,shape=(3000,4096))
    return np.ascontiguousarray(cv2.resize(pix,(2048,1500),interpolation=cv2.INTER_AREA)[::-1])
def windows(A,T,P,c):
    # 几何框仅用于选首帧的原始角点。所有三维位置由多幅原图联合求交。
    boxes=[[-.092,.092,-.56,.56],[-.536,-.38,-.221,.221],[-.46,.31,-.05,.05]]
    mask=np.zeros((1500,2048),np.uint8)
    for l,r,b,t in boxes:
        q=np.array([[l,b,0],[l,t,0],[r,t,0],[r,b,0.]])
        uv=project(rigid(q,A),T,P)[0][:,c]
        pts=np.rint((uv+.5)*.5-.5).astype('i')
        cv2.fillConvexPoly(mask,pts,255)
    return mask
def seeds(im,mask):
    p=cv2.goodFeaturesToTrack(im,maxCorners=350,qualityLevel=.001,minDistance=7,mask=mask,blockSize=5,gradientSize=3)
    if p is None:raise ValueError('初始化没有可追踪纹理')
    return p[:,0].copy()
def track(item):
    n,prev,im,points=item
    cfg=dict(winSize=(17,17),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.005),minEigThreshold=1.e-5)
    alive=np.where(np.isfinite(points[:,0]))[0]
    out=np.full_like(points,np.nan)
    diff=np.full(len(out),np.nan)
    if not len(alive):return out,diff
    v=points[alive]
    q,ok,e=cv2.calcOpticalFlowPyrLK(prev,im,v,None,**cfg)
    p,ok2,e2=cv2.calcOpticalFlowPyrLK(im,prev,q,None,**cfg)
    residual=np.linalg.norm(p-v,axis=1)
    diff[alive]=residual
    use=(ok.ravel()!=0)&(ok2.ravel()!=0)&(residual<=.5)&(q[:,0]>8)&(q[:,1]>8)&(q[:,0]<2040)&(q[:,1]<1492)
    out[alive[use]]=q[use]
    return out,diff
def sample(log,k,stop=None):
    A,T,P,y,X=load_case()
    n0,edge,n1,inc,pair=BLOCKS[k]
    seq=np.arange(n0,n1+inc,inc)
    if stop is not None:seq=seq[:stop]
    ts,t=ticks();timers=[]
    paths={c:[] for c in pair};errors={c:[] for c in pair}
    with log.stage('image_tracks'),ThreadPoolExecutor(2) as pool:
        for j,n in enumerate(seq):
            start=now();t0=time.perf_counter()
            frames=list(pool.map(lambda c:pixels(c,n),pair))
            tr=time.perf_counter()
            if j==0:
                for c,im in zip(pair,frames):
                    uv=seeds(im,windows(A[n-FIRST],T,P,c))
                    paths[c].append(uv);errors[c].append(np.full(len(uv),np.nan))
            else:
                parts=list(pool.map(track,[(n,a,b,paths[c][-1]) for a,b,c in zip(last,frames,pair)]))
                for c,(uv,d) in zip(pair,parts):
                    paths[c].append(uv);errors[c].append(d)
            last=frames
            finished=now();te=time.perf_counter()
            for c in pair:
                timers.append([CAMS[c],int(n),ts[n-FIRST,c],t[n-FIRST,c],start,finished,tr-t0,te-tr,np.isfinite(paths[c][-1][:,0]).sum()])
            if j%12==0 or j==len(seq)-1:
                log.update(completed_images=2*(j+1),frame=int(n))
                print(n,[int(np.isfinite(paths[c][-1][:,0]).sum()) for c in pair])
        for c in pair:
            uv=(np.asarray(paths[c],float)+.5)*2-.5
            np.savez(log.art/(CAMS[c]+'.npz'),frame=seq,points=uv,fb_px=2*np.asarray(errors[c]),camera=c,block=k)
        table(log.art/'每帧记录.csv','相机,帧号,原始时间戳,相对时间_秒,处理开始_北京时间,就绪_北京时间,两图读取秒,两图跟踪秒,可观测纹理点'.split(','),timers)
def fit_landmarks(uv,I,A,T,P,c):
    # 将机体当静止场景，每帧相机相对机体作刚体运动。利用射线最小二乘求自然角点坐标。
    R=T[c,:,:3]@A[I,:,:3]
    t=A[I,:,3]@T[c,:,:3].T+T[c,:,3]
    C=-np.einsum('nji,nj->ni',R,t)
    K,d=lens(P[c])
    ray=cv2.undistortPoints(uv.reshape(-1,2),K,d).reshape(*uv.shape)
    r=np.dstack((ray,np.ones(uv.shape[:2])))@R
    r/=np.linalg.norm(r,axis=-1,keepdims=True)
    Q=np.eye(3)-r[...,None]*r[...,None,:]
    M=Q.sum(0)
    b=np.einsum('nkij,nj->ki',Q,C)
    pts=np.linalg.solve(M,b[...,None])[...,0]
    h=pts@R.transpose(0,2,1)+t[:,None]
    z=h[...,2]
    xy=h[...,:2]/h[...,2:]
    r2=(xy*xy).sum(2,keepdims=True)
    predicted=xy*(1+r2*(P[c,3]+r2*P[c,4]))*P[c,0]+P[c,1:3]
    e=np.linalg.norm(predicted-uv,axis=2)
    return pts,e,np.linalg.cond(M)
def landmarks(path):
    A,T,P,y,X=load_case()
    saved={}
    for file in sorted((path/'artifacts').glob('BC*.npz')):
        store=np.load(file);c=int(store['camera']);k=int(store['block'])
        seq=store['frame'];q=store['points']
        n0,edge,n1,inc,pair=BLOCKS[k]
        I=seq-FIRST
        mask=np.isfinite(A[I,0,0]) & ((edge-seq)*inc>=10)
        use=np.isfinite(q[mask]).all((0,2))
        if not use.any():continue
        p,e,condition=fit_landmarks(q[mask][:,use],I[mask],A,T,P,c)
        rms=np.sqrt((e*e).mean(0))
        body=(abs(p[:,0]+.10)<.45)&(abs(p[:,1])<.58)&(abs(p[:,2])<.09)
        good=body&(rms<2)&(condition<1.e5)
        active=q[:,use][:,good]
        saved[c]=dict(uv=active,x=p[good],err=rms[good],frame=seq)
        print('landmarks',k,c,'features',q.shape[1],'finite',use.sum(),'in body',body.sum(),'fit',good.sum(),'err',stats(rms[body]))
        print('counts',[int(np.isfinite(z[:,0]).sum()) for z in active[::16]])
        if good.any():print('position range',p[good].min(0).round(2),p[good].max(0).round(2))
    return saved
if __name__=='__main__':
    for u in sys.argv[1:]:
        k=int(u)
        n0,edge,n1,inc,pair=BLOCKS[k]
        with Session('natural','自然纹理跟踪',2*(abs(n1-n0)+1),f'frame_{n0:06d}-frame_{n1:06d}') as log:
            sample(log,k)
            with log.stage('body'):landmarks(log.out)
