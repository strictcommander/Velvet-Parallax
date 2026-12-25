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
    dirs=np.arange(-r,r+1,dtype='f')
    q=uv.reshape(-1,2)[:,None]+nrm.reshape(-1,2)[:,None]*dirs[:,None]
    z=cv2.remap(im,q.astype('f'),None,cv2.INTER_LINEAR)
    inside=((q>0)&(q<[im.shape[1]-1,im.shape[0]-1])).all((1,2))
    return z.reshape(*uv.shape[:-1],-1),inside.reshape(*uv.shape[:-1])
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
def collect(dest):
    T,P,C,X,A,y,path=source()
    pair,inner,basis=prepare_model()
    train=frame_pack(26,T,P,C,X,A,y)
    start=time.perf_counter()
    n=30;r=64
    event(dest,'轮廓采样开始',views=len(train),source=str(path.relative_to(LAB)))
    rows=[]
    with ThreadPoolExecutor(3) as pool:
        for k,item in enumerate(pool.map(capture,((f,c,T,P,pair,inner,A[f-FIRST],n,r) for f,c in train)),1):
            rows.append(item)
            if k%16==0:print('progress',k,flush=True)
    uv,nrm,data,valid,grad,ds,seconds,started,stopped=map(np.array,zip(*rows))
    stamp,rel=ticks()
    assert all(not (blind_mask()|validation_frames())[f-FIRST] for f,c in train)
    table(dest/'原始观测来源.csv','帧号,相机,图片名,设备时间戳,相对时间_秒,读取耗时_秒,采样开始_北京时间,采样结束_北京时间'.split(','),
           ([f,CAMS[c],files(CAMS[c],f).name,stamp[f-FIRST,c],rel[f-FIRST,c],seconds[i],started[i],stopped[i]] for i,(f,c) in enumerate(train)))
    with (dest/'profiles.npz').open('xb') as f:
        np.savez(f,uv=uv,normal=nrm,profiles=data,valid=valid,grad=grad,spacing=ds,pairs=pair,inside=inner,basis=basis,keys=np.array(train))
    event(dest,'轮廓采样结束',seconds=time.perf_counter()-start)
def calibrate(src,dest):
    start=time.perf_counter()
    event(dest,'形状拟合开始',source=str(src.relative_to(LAB)))
    data=np.load(src/'profiles.npz')
    pair,inner,basis=data['pairs'],data['inside'],data['basis']
    profiles=data['profiles']
    key=data['keys']
    N,L,n,_=profiles.shape
    q=(np.arange(n)+.5)/n
    fit=pair.copy();results=[];raw=[]
    sigmas=(22.,12.,7.,4.,2.5)
    for l,(name,_,_) in enumerate(LINES):
        keep=data['valid'][:,l].reshape(-1)
        # 每端点在垂直于直线的两个方向上自由移动。仅约束直线本身的四个自由度。
        H=data['grad'][:,l]@basis[l].T
        J=np.concatenate([H*(1.-q[:,None]),H*q[:,None]],axis=-1).reshape(-1,4)
        Z=profiles[:,l].reshape(-1,profiles.shape[-1])
        p=np.zeros(4)
        for sigma in sigmas:
            blur=min(2.5,max(1.,sigma/5))
            peaks=peak_data(intensity_slope(Z,blur))
            for it in range(12):
                expected=J@p
                ids,obs,amp=strongest(peaks,len(J),expected,sigma)
                active=keep[ids]
                ids=ids[active];obs=obs[active];amp=amp[active]
                if not len(ids):raise ArithmeticError(name+'没有真实边缘观测')
                residual=obs-expected[ids]
                # 柯西误差模型；弱梯度剖面提供较少信息。
                weight=amp/(1.+(residual/sigma)**2)
                js=J[ids]
                design=(js.T*weight)@js
                if np.linalg.matrix_rank(design)<4:raise ArithmeticError(name+'不具备空间约束')
                step=np.linalg.solve(design,(js.T*weight)@residual)
                p+=step
                if np.max(abs(step))<1.e-6:break
        fit[l]+=p.reshape(2,2)@basis[l]
        close=abs(residual)<=2.5
        results.append([l,name,len(ids),int(close.sum()),*p,np.linalg.cond(design),float(np.median(amp)),float(np.median(amp[close])) if close.any() else ''])
        print(l,name,'mm',np.round(p*1000,1),'support',round(close.mean(),3),'slope',round(float(np.median(amp)),2),flush=True)
        for row,offset,a,d in zip(ids,obs,amp,residual):
            i,j=divmod(int(row),n)
            raw.append([key[i,0],CAMS[key[i,1]],name,j,float(offset),float(a),float(d)])
    with (dest/'lines.npz').open('xb') as f:np.savez(f,lines=fit,inner=inner,keys=key)
    table(dest/'直线拟合.csv','编号,线名,剖面数,法向误差不超过2p5px数,端点1偏移a_m,端点1偏移b_m,端点2偏移a_m,端点2偏移b_m,条件数,中位梯度,近邻中位梯度'.split(','),results)
    table(dest/'训练剖面.csv','帧号,相机,线名,采样序号,测量偏移_px,边缘梯度,拟合残差_px'.split(','),raw)
    event(dest,'形状拟合结束',seconds=time.perf_counter()-start)
if __name__=='__main__':
    folder=newrun('背面边线实验')
    if len(sys.argv)==1:
        collect(folder)
        src=folder
    else:src=Path(sys.argv[1]).resolve()
    calibrate(src,folder)
