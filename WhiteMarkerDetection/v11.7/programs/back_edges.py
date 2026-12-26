"""机背边缘的有向灰度观测。跨帧只共享机体直线模型，不对运动轨迹做插值。"""
from back_geometry import *
def samples(pair,n):
    s=(np.arange(n)+.5)/n
    return pair[:,0,None,:]*(1.-s[:,None])+pair[:,1,None,:]*s[:,None]
def normals(uv,inner):
    # 法线指向实体内部；只用由外部暗背景进入泡沫材料的正灰度跃变。
    tang=np.gradient(uv,axis=1)
    d=np.linalg.norm(tang,axis=-1)
    normal=np.stack([-tang[:,:,1],tang[:,:,0]],-1)/d[:,:,None]
    sign=np.sign(((inner[:,None,:]-uv)*normal).sum(-1))
    return normal*sign[:,:,None],d
def extract(im,uv,nrm,r):
    # 每条法向采样线为仿射函数，像面矩形是凸集，边界极值和严格有效性均由端点决定。
    directions=np.arange(-r,r+1,dtype='f')
    middle=np.ascontiguousarray(uv.reshape(-1,2).T)
    unit=np.ascontiguousarray(nrm.reshape(-1,2).T)
    q=middle[:,:,None]+unit[:,:,None]*directions
    dims=np.asarray(im.shape[::-1])
    ends=np.stack((q[:,:,0],q[:,:,-1]),axis=-1)
    valid=((ends>0)&(ends<dims[:,None,None]-1)).all((0,2))
    low=ends.min(axis=(1,2)).astype('f')
    high=ends.max(axis=(1,2)).astype('f')
    lo=np.maximum(np.floor(low).astype(int)-1,0)
    hi=np.minimum(np.ceil(high).astype(int)+2,dims)
    if np.any(lo>=hi):
        z=np.zeros(q.shape[1:],dtype=im.dtype)
    else:
        crop=np.ascontiguousarray(im[::-1][lo[1]:hi[1],lo[0]:hi[0]])
        grid=q.astype('f')
        grid-=lo.astype('f')[:,None,None]
        z=cv2.remap(crop,grid[0],grid[1],cv2.INTER_LINEAR)
    return z.reshape(*uv.shape[:-1],-1),valid.reshape(*uv.shape[:-1])

def intensity_slope(z,sigma):
    u=z.reshape(-1,z.shape[-1]).astype('f')
    filt=cv2.GaussianBlur(u,(2*int(np.ceil(3*sigma))+1,1),sigmaX=sigma)
    a=np.gradient(filt,axis=1)
    return a.reshape(z.shape)
def peak_data(slopes):
    # 一维亮度阶跃经高斯核卷积后的导数峰。三点局部二次曲线给出亚像素位置。
    s=slopes.reshape(-1,slopes.shape[-1])
    ids,offsets=np.where((s[:,1:-1]>s[:,:-2])&(s[:,1:-1]>=s[:,2:])&(s[:,1:-1]>0))
    offsets+=1
    a=s[ids,offsets-1];b=s[ids,offsets];c=s[ids,offsets+1]
    delta=.5*(a-c)/(a-2*b+c)
    return ids,offsets+delta-s.shape[1]//2,b-.25*(a-c)*delta
def strongest(peak,count,expected,sigma):
    # 高斯位置似然乘正向边缘强度，每个法向剖面至多对应一个实测点。
    rows,positions,amplitude=peak
    value=amplitude*np.exp(-.5*((positions-expected[rows])/sigma)**2)
    score=np.zeros(count)
    np.maximum.at(score,rows,value)
    chosen=(value==score[rows])&(value>0)
    q=rows[chosen]
    # 完全同分的多个峰无法凭灰度区分，记录为无唯一交点。
    unique=np.bincount(q,minlength=count)[q]==1
    return q[unique],positions[chosen][unique],amplitude[chosen][unique]
def capture(item):
    frame,c,T,P,pair,ref,A,n,r=item
    at=now()
    im,seconds=read((frame,c))
    sample=samples(pair,n).reshape(-1,3)
    uv,J=view_jac(sample,A,T[c],P[c])
    uv=uv.reshape(len(pair),n,2)
    inner=proj(under(ref,A),T[c],P[c])
    nrm,ds=normals(uv,inner)
    profile,valid=extract(im,uv,nrm,r)
    grad=np.einsum('lnj,lnjk->lnk',nrm,(J[:,:,3:]@A[:,:3]).reshape(len(pair),n,2,3))
    return uv,nrm,profile,valid,grad,ds,seconds,at,now()
def fit_edge(job):
    # 初始拟合只依赖本条边。按编号收回结果后，才估计十五条边共用的厚度。
    l,basis,valid,grad,profiles=job
    name=LINES[l][0]
    n=profiles.shape[1]
    q=(np.arange(n)+.5)/n
    keep=valid.reshape(-1)
    H=grad@basis.T
    J=np.concatenate([H*(1.-q[:,None]),H*q[:,None]],axis=-1).reshape(-1,4)
    Z=profiles.reshape(-1,profiles.shape[-1])
    p=np.zeros(4)
    previous=None
    for sigma in (22.,12.,7.,4.,2.5):
        blur=min(2.5,max(1.,sigma/5))
        if blur!=previous:
            peaks=peak_data(intensity_slope(Z,blur))
            previous=blur
        for it in range(12):
            expected=J@p
            ids,obs,amp=strongest(peaks,len(J),expected,sigma)
            active=keep[ids]
            ids=ids[active];obs=obs[active];amp=amp[active]
            if not len(ids):raise ArithmeticError(name+'没有真实边缘观测')
            residual=obs-expected[ids]
            # 柯西误差模型。较弱的梯度剖面对该边贡献较低权重。
            weight=amp/(1.+(residual/sigma)**2)
            js=J[ids]
            normal=js.T*weight
            design=normal@js
            if np.linalg.matrix_rank(design)<4:raise ArithmeticError(name+'不具备空间约束')
            update=np.linalg.solve(design,normal@residual)
            p+=update
            if np.max(abs(update))<1.e-6:break
    return l,p,ids,obs,amp,residual,np.linalg.cond(design)


def calibrate(src,dest,processes):
    start=time.perf_counter()
    event(dest,'形状拟合开始',source=str(src.relative_to(dest.parent)))
    # 同一归档内的灰度、梯度和测量范围各读一次。
    with np.load(src/'profiles.npz')as record:
        data={k:record[k] for k in ('pairs','inside','basis','profiles','keys','grad','valid')}
    pair,basis=data['pairs'],data['basis']
    profiles=data['profiles']
    key=data['keys']
    N,L,n,_=profiles.shape
    if L!=len(LINES):raise ValueError('原图边线数量不一致')
    fit=pair.copy();results=[];raw=[]
    jobs=((l,basis[l],data['valid'][:,l],data['grad'][:,l],profiles[:,l]) for l in range(L))
    for l,p,ids,obs,amp,residual,condition in processes.map(fit_edge,jobs):
        name=LINES[l][0]
        fit[l]+=p.reshape(2,2)@basis[l]
        close=abs(residual)<=2.5
        results.append([l,name,len(ids),int(close.sum()),*p,condition,float(np.median(amp)),float(np.median(amp[close])) if close.any() else ''])
        print(l,name,'mm',np.round(p*1000,1),'support',round(close.mean(),3),'slope',round(float(np.median(amp)),2),flush=True)
        for row,offset,a,d in zip(ids,obs,amp,residual):
            i,j=divmod(int(row),n)
            raw.append([key[i,0],CAMS[key[i,1]],name,j,float(offset),float(a),float(d)])
    from thickness import calibrate_depth
    calibrate_depth(dest,data,fit)
    table(dest/'初始中心线拟合.csv','编号,线名,剖面数,法向误差不超过2p5px数,端点1偏移a_m,端点1偏移b_m,端点2偏移a_m,端点2偏移b_m,条件数,中位梯度,近邻中位梯度'.split(','),results)
    table(dest/'初始中心线剖面.csv','帧号,相机,线名,采样序号,测量偏移_px,边缘梯度,拟合残差_px'.split(','),raw)
    event(dest,'形状拟合结束',seconds=time.perf_counter()-start)
