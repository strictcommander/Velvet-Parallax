"""四机模型复核。固定保留块，分别报告双机以上重建和三机以上留一机预测。"""
from geometry import CAMS,LAB,FRAMES,MARKS,legacy,validation_frames,read_prior,cams,centers,project as project4,triangulate as triangulate4,world,pc,np,cv2
from pathlib import Path
from itertools import combinations
from datetime import datetime,timezone,timedelta
import csv,json,sys
cv2.setNumThreads(1)

def lens(p):
    f,cx,cy,k=p[:4]
    k2=p[4] if len(p)==5 else 0.
    if len(p) not in (4,5):raise ValueError('不支持的相机模型')
    return np.array([[f,0,cx],[0,f,cy],[0,0,1.]]),np.array([k,k2,0.,0.])
def project(X,T,P):
    # 四参数直接沿用主线。五参数在同一零基像素系下增加径向四次项 k2。
    if P.shape==(4,4):return project4(X,T,P)
    if P.shape!=(4,5):raise ValueError('相机参数维数未知')
    V=np.einsum('...j,cij->...ci',X,T[:,:,:3])+T[:,:,3]
    Z=V[...,2]
    p=V[...,:2]/Z[...,None]
    r2=(p*p).sum(-1)
    u=p*(P[:,0]*(1.+r2*(P[:,3]+r2*P[:,4])))[...,None]+P[:,1:3]
    return u,Z
def triangulate(x,T,P):
    if P.shape==(4,4):return triangulate4(x,T,P)
    if P.shape!=(4,5):raise ValueError('相机参数维数未知')
    flat=x.reshape(-1,4,2)
    use=np.isfinite(flat[...,0])
    ideal=np.empty_like(flat)
    for c,p in enumerate(P):
        K,d=lens(p)
        ideal[:,c]=cv2.undistortPoints(flat[:,c].copy(),K,d,P=K).reshape(-1,2)
    Q=P[:,:4].copy()
    Q[:,3]=0.
    # 先用去畸变射线三角化，再在未校正原图像素上最小化重投影误差。
    X,_=triangulate4(ideal,T,Q)
    active=use.sum(1)>=2
    if not np.array_equal(active,np.isfinite(X[:,0])):raise ArithmeticError('初始射线交会失败')
    if active.any():
        U=X[active].copy()
        select=use[active]
        for _ in range(12):
            pred,z=project(U,T,P)
            if np.any(z[select]<=0):raise ArithmeticError('三角点位于相机后方')
            J=np.stack([(project(U+dx,T,P)[0]-pred)*1.e6 for dx in np.eye(3)*1.e-6],axis=-1)
            G=np.where(select[:,:,None,None],J,0.).reshape(-1,8,3)
            error=np.where(select[:,:,None],flat[active]-pred,0.).reshape(-1,8,1)
            B=G.transpose(0,2,1)
            step=np.linalg.solve(B@G,B@error)[:,:,0]
            U+=step
            if np.max(abs(step))<1.e-9:break
        else:raise ArithmeticError('原像素三角测量未收敛')
        X[active]=U
    err=np.linalg.norm(project(X,T,P)[0]-flat,axis=-1)
    return X.reshape(*x.shape[:-2],3),err.reshape(x.shape[:-1])

def now():
    return datetime.now(timezone(timedelta(hours=8)))
def stats(values):
    a=np.asarray(values)
    if not np.isfinite(a).all():raise ValueError('评估不允许移除数值异常点')
    if not a.size:return {'n':0}
    return dict(n=a.size,median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(np.max(a)),rms=float(np.mean(a*a)**.5))
def csvout(out,name,keys,rows):
    with (out/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(keys.split(','))
        w.writerows(rows)
def scores(T,P,x):
    eligible=np.isfinite(x[...,0])
    count=eligible.sum(-1)
    X,e=triangulate(x,T,P)
    if not np.array_equal(np.isfinite(X[...,0]),count>=2):raise ValueError('三角点数不一致')
    y,z=project(X,T,P)
    if np.any(z[eligible&(count>=2)[...,None]]<=0):raise ValueError('相机后方存在三维点')
    loo=np.full_like(x,np.nan)
    for c in range(4):
        drop=x.copy()
        drop[...,c,:]=np.nan
        p=triangulate(drop,T,P)[0]
        loo[...,c,:]=project(p,T,P)[0][...,c,:]-x[...,c,:]
    re=(count>=2)[...,None]&eligible
    held=(count>=3)[...,None]&eligible
    depth=np.linalg.norm(loo,axis=-1)
    if not np.array_equal(held,np.isfinite(depth)):raise ValueError('留机观测数不一致')
    def metric(mask,err):
        return dict(total=stats(err[mask]),cams={cam:stats(err[...,c][mask[...,c]]) for c,cam in enumerate(CAMS)})
    spans={}
    for i,j in combinations(range(4),2):
        delta=np.linalg.norm(X[:,i]-X[:,j],axis=-1)
        d=delta[np.isfinite(delta)]
        metrics=dict(n=len(d))
        if d.size:
            metrics.update(median_m=float(np.median(d)),p95_abs_deviation_mm=float(np.percentile(abs(d-np.median(d)),95)*1000))
        spans[MARKS[i]+'_'+MARKS[j]]=metrics
    return dict(reprojection=metric(re,e),held_camera=metric(held,depth),spans=spans),X,loo,e
def read_colmap(case,train):
    folder=LAB/'work'/case/'0'
    recon=pc.Reconstruction(folder)
    if recon.num_reg_images()!=4:raise RuntimeError('四机没有全部注册')
    for i,im in enumerate(sorted(recon.images.values(),key=lambda v:v.name)):
        z=train[:,i].reshape(-1,2)
        expected=z[np.isfinite(z[:,0])]
        actual=np.array([p.xy for p in im.points2D])-.5
        if actual.shape!=expected.shape or np.max(np.abs(expected-actual))>.0005:
            raise ValueError('训练数据与相机特征不一致，检查保留时间块')
    t,p=cams(folder)
    T,scale=world(t,read_prior())
    return T,p,dict(calibration_points=recon.num_points3D(),n_cameras=recon.num_reg_images(),meters_per_colmap_unit=float(scale),K=p.tolist(),center=centers(T).tolist(),pair08_m=float(np.linalg.norm(centers(T)[3]-centers(T)[2])))
def evaluate(out):
    val=validation_frames()
    full={'v5':legacy(),'v81':np.load(LAB/'work/temporal_v81.npy')}
    evaluations={};table=[];detail=[]
    for tag,source in [('rig02','v5'),('rig03','v81')]:
        for kind in ('fixed','free'):
            name=tag+'/'+kind
            T,P,meta=read_colmap(name,full[source][~val])
            evaluations[name]=meta
            for label,obs in full.items():
                x=obs[val].transpose(0,2,1,3)
                metrics,X,loo,e=scores(T,P,x)
                meta[label]=metrics
                a=metrics['reprojection']['total'];b=metrics['held_camera']['total']
                print(name,label,'重投影',a['n'],round(a['p95'],4),'留一机',b['n'],round(b['p95'],4),'第二对基线',round(meta['pair08_m'],6))
                table.append([name,label,a['n'],a['median'],a['p95'],b['n'],b['median'],b['p95'],meta['pair08_m']])
                for i,k,c in np.argwhere(np.isfinite(e)):
                    u,v=loo[i,k,c]
                    detail.append([name,label,FRAMES[val][i],MARKS[k],CAMS[c],*x[i,k,c],e[i,k,c],u if np.isfinite(u) else '',v if np.isfinite(v) else ''])
    csvout(out,'模型同口径对比.csv','模型,观测来源,重投影数量,重投影中位_px,重投影P95_px,留机数量,留机中位_px,留机P95_px,第二相机对基线_m',table)
    csvout(out,'保留块逐点残差.csv','模型,观测来源,帧序,身份,相机,x,y,重投影距离_px,留机预测减观测x_px,留机预测减观测y_px',detail)
    return evaluations

# 由未参与地面坐标建立的两台相机的背景图指定可见区段。
# 每项是内框边序号、该边的两个近似端点，沿内框顺时针方向。
# PC01-C0 下边在画面外，两路的部分右边和上边均被实验台遮挡。
# 只指定背景中能直接辨认且连续超过预览图 60 像素的内边，坐标来自 600×285 预览图。
SECTIONS={
    0:[(0,(195,272),(227,137)),(1,(244,123),(318,127))],
    1:[(0,(246,266),(201,137)),(1,(210,118),(276,105)),(3,(445,238),(311,269))]}
def edge_control(im,first,second):
    # 直接在原始像素空间对整段积分求正向梯度最大的直线。
    # 尝试的两端法向偏移只由手工搜索带规定，完全不使用任何相机外参。
    a,b=(np.array([first,second],float)+.5)/.3-.5+[850,2050]
    v=b-a
    n=np.array([-v[1],v[0]])/np.linalg.norm(v)
    t=np.linspace(0,1,int(np.linalg.norm(v)))
    z=a+t[:,None]*v
    offset=np.arange(-34.,35.)
    coord=(z[:,None]+n*offset[:,None]).astype('f')
    if np.any(coord<0) or np.any(coord>=[im.shape[1]-1,im.shape[0]-1]):raise ValueError('搜索带超出画面')
    strip=cv2.remap(im.astype('f'),coord,None,cv2.INTER_LINEAR)
    grad=np.gradient(cv2.GaussianBlur(strip,(9,3),1.35),axis=1)
    d=np.arange(-27.,28.)
    def fit(d1,d2):
        x=d1.reshape(-1,1,1)*(1.-t)+d2.reshape(1,-1,1)*t-offset[0]
        j=np.floor(x).astype(np.int64)
        s=np.arange(len(t))
        r=grad[s,j]*(1.-(x-j))+grad[s,j+1]*(x-j)
        score=r.mean(2)
        ix=np.unravel_index(np.argmax(score),score.shape)
        return d1[ix[0]],d2[ix[1]],float(score[ix])
    u,v,mean=fit(d,d)
    du=np.linspace(-1.,1.,21)
    u,v,mean=fit(du+u,du+v)
    if not (-27<u<27 and -27<v<27 and mean>0):raise ValueError('未找到闭合搜索带中的正边缘')
    return z+((1.-t)*u+v*t)[:,None]*n,mean
def controls():
    lines=[]
    for c,items in SECTIONS.items():
        im=cv2.imread(str(LAB/'work/scene/images'/(CAMS[c]+'.png')),0)
        for j,(edge,left,right) in enumerate(items):
            points,contrast=edge_control(im,left,right)
            lines.append((c,j,edge,points,contrast))
    return lines
def control_errors(T,P,ground,lines):
    result=[]
    for c,j,edge,points,contrast in lines:
        f,cx,cy=P[c,:3]
        K,d=lens(P[c])
        obs=cv2.undistortPoints(points,K,d,P=K).reshape(-1,2)
        q=ground[[edge,(edge+1)%4]]@T[c,:,:3].T+T[c,:,3]
        left,right=q[:,:2]/q[:,2:]*f+[cx,cy]
        vec=right-left
        normal=np.array([-vec[1],vec[0]])/np.linalg.norm(vec)
        residual=(obs-left)@normal
        result.append(dict(camera=CAMS[c],segment=j,edge=edge,count=len(points),mean_gradient=contrast,mean_px=float(np.mean(residual)),
                           rms_px=float(np.mean(residual*residual)**.5),first=points[0].tolist(),last=points[-1].tolist()))
    return result

def timing_diagnostic(out,name,T,P,x):
    # 文件时间戳有不同的设备零点，只检查各通道的相对时标。
    from recording import ticks
    stamp,rel=ticks()
    rows=[]
    index=FRAMES-FRAMES[0]
    blocks=index//16
    val=validation_frames()
    rays=[]
    for c,p in enumerate(P):
        K,d=lens(p)
        u=cv2.undistortPoints(x[:,:,c].reshape(-1,2),K,d).reshape(len(FRAMES),4,2)
        rays.append(np.concatenate([u,np.ones_like(u[...,:1])],axis=-1))
    C=centers(T)
    for a,b in combinations(range(4),2):
        # 对极残差对时间差的一阶导数。只在同一分块内取完整的相邻三帧，不生成或改写任何坐标。
        R=T[b,:,:3]@T[a,:,:3].T
        trans=T[b,:,:3]@(C[a]-C[b])
        E=np.cross(trans[:,None],R,axis=0)
        u=rays[a];w=rays[b]
        la=w@E;lb=u@E.T
        den=np.sqrt(np.sum(la[...,:2]**2,axis=-1)/P[a,0]**2+np.sum(lb[...,:2]**2,axis=-1)/P[b,0]**2)
        residual=(u*la).sum(-1)/den
        va=(u[2:]-u[:-2])/(rel[2:,a]-rel[:-2,a])[:,None,None]
        vb=(w[2:]-w[:-2])/(rel[2:,b]-rel[:-2,b])[:,None,None]
        z=((vb*lb[1:-1]).sum(-1)-(va*la[1:-1]).sum(-1))/(2*den[1:-1])
        r=residual[1:-1]
        use=np.isfinite(r)&np.isfinite(z)&(blocks[2:]==blocks[:-2])[:,None]
        train=use&~val[1:-1,None]
        valid=use&val[1:-1,None]
        def fit(keep):
            if keep.sum()<2:return None
            mat=np.column_stack([z[keep],np.ones(keep.sum())])
            if np.linalg.matrix_rank(mat)<2:return None
            return float(np.linalg.lstsq(mat,r[keep],rcond=None)[0][0])
        dt=fit(train);dt_val=fit(valid)
        raw=stats(r[valid]-np.mean(r[valid]))['rms'] if valid.any() else ''
        with_dt=''
        if dt is not None and valid.any():
            resid=r[valid]-dt*z[valid]
            with_dt=stats(resid-np.mean(resid))['rms']
        rows.append([name,CAMS[a],CAMS[b],int(train.sum()),int(valid.sum()),float(np.max(abs(rel[:,a]-rel[:,b]))*1.e6),
                     1000*dt if dt is not None else '',1000*dt_val if dt_val is not None else '',raw,with_dt])
    return rows

def span_diagnostic(name,T,P,x):
    # 逐点三角测量的距离不使用刚体模板，基准来自标定时间内的同一距离中位数。
    y=x[:,[1,3]]
    val=validation_frames()
    X,e=triangulate(y,T,P)
    distance=np.linalg.norm(X[:,0]-X[:,1],axis=-1)
    ref=float(np.nanmedian(distance[~val]))
    good=np.isfinite(distance)
    base=centers(T)
    rows=[]
    for i in np.flatnonzero(good):
        delta=(distance[i]-ref)*1000
        pos=X[i]
        u=(pos[0]-pos[1])/distance[i]
        camera_sets=[]
        radius=[];edge=[];angle=[]
        variance=0.
        uv,z=project(pos,T,P)
        J=np.stack([(project(pos+d,T,P)[0]-uv)*1.e6 for d in np.eye(3)*1.e-6],axis=-1)
        for j in range(2):
            cams=np.flatnonzero(np.isfinite(y[i,j,:,0]))
            camera_sets.append('/'.join(str(c) for c in cams))
            pixels=y[i,j,cams]
            r=np.linalg.norm((pixels-P[cams,1:3])/P[cams,0,None],axis=1)
            radius.append(float(r.max()))
            edge.append(float(np.minimum(pixels,[4095.,2999.]-pixels).min()))
            V=base[cams]-pos[j]
            V/=np.linalg.norm(V,axis=1,keepdims=True)
            angle.append(float(np.degrees(np.arccos(np.clip(np.abs(V@V.T).min(),0,1)))))
            A=J[j,cams].reshape(-1,3)
            variance+=float(u@np.linalg.solve(A.T@A,u))
        rows.append([name,FRAMES[i],bool(val[i]),*camera_sets,distance[i],ref,delta,min(angle),min(edge),max(radius),
                     float(1.e3*np.sqrt(variance)),float(np.nanmax(e[i]))])
    return rows


# 正面纸靶左右两栏图案不对称。每行取左栏右上、右下两个鞍点与右栏四角。
# 仅在同一设备对内对应，禁止两对机位间以图案重复为由拼接。
ORIGINS=[(2231,445),(2327,322),(1255,322),(2087,306)]
SADDLES=[
    [[171,113],[168,164],[220,115],[270,118],[267,168],[217,166],
     [165,213],[162,263],[214,215],[264,218],[261,267],[211,265],
     [158,312],[155,361],[207,314],[257,317],[254,366],[204,363]],
    [[163,134],[160,182],[206,135],[249,136],[246,184],[203,183],
     [157,230],[154,277],[200,231],[243,232],[240,278],[197,277],
     [150,324],[147,371],[190,323],[232,324],[229,370],[188,370]],
    [[167,118],[166,172],[220,122],[273,126],[272,180],[219,176],
     [166,226],[165,281],[219,231],[271,235],[269,289],[218,286],
     [165,334],[164,388],[217,338],[269,343],[268,397],[216,393]],
    [[165,107],[166,162],[219,104],[271,102],[272,157],[220,159],
     [165,220],[165,275],[218,217],[269,214],[268,270],[217,273],
     [164,331],[164,385],[217,327],[268,323],[268,378],[217,382]]]
def head_locations():
    points=[];diagnostics=[]
    for c,k in enumerate(CAMS):
        X,Y=ORIGINS[c]
        im=cv2.imread(str(LAB/'work/scene/images'/(k+'.png')),0)[Y:Y+488,X:X+380]
        guess=np.asarray(SADDLES[c],dtype='f')
        q=cv2.cornerSubPix(im,guess.copy(),(5,5),(-1,-1),(3,60,.0001))
        b=np.array([[1,1],[-1,-1],[-1,1],[1,-1]])
        patch=cv2.remap(im,(q[:,None]+3.5*b).astype('f'),None,cv2.INTER_LINEAR).astype(float)
        contrast=(patch[:,:2]-patch[:,2:]).mean(1)
        expected=np.tile(np.array([1,-1,-1,1,-1,1]),3)
        if not np.all(contrast*expected>0):raise ArithmeticError(f'{k} 鞍点黑白极性不符')
        if np.max(abs(q-guess))>5:raise ArithmeticError('鞍点超出定位窗口')
        diagnostics.append([CAMS[c],float(np.linalg.norm(q-guess,axis=1).max()),(contrast*expected).tolist()])
        points.append(q.astype(float)+[X,Y])
    return np.stack(points),diagnostics
def head_pairs(Q,T,P):
    out=[]
    for a,b in ((0,1),(2,3)):
        u=np.full((18,4,2),np.nan)
        u[:,[a,b]]=Q[[a,b]].transpose(1,0,2)
        X,e=triangulate(u,T,P)
        if not np.isfinite(X).all():raise ArithmeticError('纸靶角点三角化失败')
        Y=X.reshape(3,6,3)
        across=(Y[:,3]-Y[:,2]).mean(0)
        down=(Y[:,5]-Y[:,2]).mean(0)
        n=np.cross(down,across);n/=np.linalg.norm(n)
        center=X.mean(0)
        z=(centers(T)-center)@n
        planarity=stats(abs((X-center)@n)*1000)
        edges=np.linalg.norm(Y[:,[2,3,4,5]]-Y[:,[3,4,5,2]],axis=-1)
        out.append(dict(pair=[a,b],mean_center_m=center.tolist(),normal=n.tolist(),camera_side_m=z.tolist(),nonplanarity_mm=planarity,
                        error_px=stats(e[:,[a,b]]),edge_median_mm=float(np.median(edges)*1000),raw=X.tolist()))
    return out

def inspect_models(folder,files):
    from rig_refine import ground_frame
    base=np.load(LAB/'work/base.npz')
    lines=controls()
    Q,checks_img=head_locations()
    pages=[]
    sets={}
    for name in ('rig02/fixed','rig03/fixed','rig03/free'):
        T,P=cams(LAB/'work'/name/'0')
        T,_=world(T,read_prior())
        T,W,err=ground_frame(T,P,base['corners'])
        sets[name]=dict(T=T,P=P,ground=W)
    for filename in files:
        a=np.load(filename)
        if Path(filename).stem in sets:raise ValueError('标定名称重复')
        sets[Path(filename).stem]={k:a[k] for k in ('T','P','ground')}
    x=np.load(LAB/'work/temporal_v81.npy').transpose(0,2,1,3)
    report={};spans=[];timing=[];checks=[]
    for label,data in sets.items():
        T=data['T'];P=data['P'];C=centers(T)
        delta=control_errors(T,P,data['ground'],lines)
        ctrl_rms=float(np.sqrt(np.mean([q['rms_px']**2 for q in delta])))
        velo=timing_diagnostic(folder,label,T,P,x)
        lengths=span_diagnostic(label,T,P,x)
        surfaces=head_pairs(Q,T,P)
        report[label]=dict(PC01_lines=delta,control_segment_rms_px=ctrl_rms,PC08_baseline_m=float(np.linalg.norm(C[2]-C[3])),
                           separate_targets=surfaces)
        for q in surfaces:
            a,b=q['pair']
            for j,p in enumerate(q['raw']):
                pages.append([label,CAMS[a],CAMS[b],j,*Q[a,j],*Q[b,j],checks_img[a][2][j],checks_img[b][2][j],*p])
        print(label,'两面独立纸靶P95',np.round([q['error_px']['p95'] for q in surfaces],4))
        for r in delta:
            checks.append([label,r['camera'],r['edge'],r['count'],r['mean_gradient'],r['mean_px'],r['rms_px']])
        print(label,'靶框',round(ctrl_rms,2),np.round([q['mean_px'] for q in delta],2),'基线',round(report[label]['PC08_baseline_m'],5))
        timing.extend(velo);spans.extend(lengths)
    csvout(folder,'独立纸靶.csv','标定,相机一,相机二,配对内角点号,图1x,图1y,图2x,图2y,黑白对比度1,黑白对比度2,X_m,Y_m,Z_m',pages)
    csvout(folder,'独立地面框.csv','标定,相机,边序,像素数,平均梯度,法向偏差均值_px,法向均方根_px',checks)
    csvout(folder,'主翼与尾翼右翼距离.csv','标定,帧号,保留块,主翼视图,尾翼视图,距离_m,训练期中位_m,差值_mm,两点最小交会角_deg,最近边缘_px,最大归一化半径,局部灵敏度_mm每px,最大重投影_px',spans)
    csvout(folder,'相对时钟和运动残差.csv','标定,相机一,相机二,训练观测,保留观测,相对钟差上界_us,训练等效时差_ms,保留等效时差_ms,保留对极残差标准差_px,扣除时间一阶项后标准差_px',timing)
    return report

if __name__=='__main__':
    start=now()
    out=LAB/'work'/'rig_review'/start.strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out,flush=True)
    report=inspect_models(out,sys.argv[2:]) if sys.argv[1:2]==['compare'] else evaluate(out)
    with (out/'models.json').open('x') as f:
        json.dump(dict(started=start.isoformat(),finished=now().isoformat(),validation_frames=FRAMES[validation_frames()].tolist(),models=report),f,ensure_ascii=False,indent=2,allow_nan=False)
