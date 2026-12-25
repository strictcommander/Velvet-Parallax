"""用首报的神经网络坐标定位三个图案，逐帧从原始图像测量中心。"""
from board import *
from recording import *
from time import perf_counter
NAMES=['棋盘角点','圆环中心','灰度散斑']
D=np.linspace(0,2*np.pi,192,endpoint=False)
U=np.column_stack([np.cos(D),np.sin(D)])
R=np.arange(22.,65.,.5)
RAYS=(U[:,None]*R[:,None]).astype('f')
G=np.arange(-16.,17.)
def saddle(im,center):
    # 高斯平滑图像的一阶导数在角点为零，二阶导数的特征值异号。
    x,y=np.rint(center).astype(int)
    raw=im[y-16:y+17,x-16:x+17].astype(float)
    pos=center-[x,y]
    for itr in range(15):
        a=G-pos[0];b=G-pos[1]
        s=3.5**2
        q=np.exp(-.5*a*a/s);r=np.exp(-.5*b*b/s)
        z=raw*r[:,None]*q
        ax=z.sum(0);by=z.sum(1)
        cross=b@z@a/s
        H=np.array([[((a*a/s)-1)@ax,cross],[cross,((b*b/s)-1)@by]])
        if np.linalg.det(H)>=0:raise ArithmeticError('不是鞍点')
        step=np.linalg.solve(H,np.array([a@ax,b@by]))
        pos-=step
        if np.linalg.norm(pos)>5:raise ArithmeticError('角点不在目标区域内')
        if np.linalg.norm(step)<1.e-6:return pos+[x,y]
    raise ArithmeticError('鞍点未收敛')
def ring(im,center):
    # 分开测量黑环两条边，不把图案纸的边缘作为圆周。
    x,y=np.rint(center).astype(int)
    patch=im[y-68:y+69,x-68:x+69].astype('f')
    values=cv2.remap(patch,RAYS+np.asarray(center-[x,y]+68,dtype='f'),None,cv2.INTER_CUBIC)
    white0,black,white1=(values[:,mask].mean(1) for mask in (R<26,(R>=39)&(R<48),R>=61))
    if min((white0-black).min(),(white1-black).min())<45:raise ArithmeticError('内外平台灰度不足')
    es=[]
    for a,white,sgn,interval in [(0,white0,-1,R<41),(1,white1,1,R>=43)]:
        z=(values[:,interval]-(white+black)[:,None]/2)*sgn
        pos=(z[:,:-1]<=0)&(z[:,1:]>0)
        if not np.all(pos.sum(1)==1):raise ArithmeticError('圆环径向交点不唯一')
        i,j=np.where(pos)
        rc=R[interval][j]-.5*z[i,j]/(z[i,j+1]-z[i,j])
        pts=(U*rc[:,None]).astype('f')
        ctr,diam,theta=cv2.fitEllipseDirect(pts)
        if not np.isfinite(ctr).all():raise ArithmeticError('拟合退化')
        es.append(np.array(ctr)+center)
    diff=np.linalg.norm(es[0]-es[1])
    if diff>1:raise ArithmeticError('内圆与外圆不同心')
    return np.mean(es,0),diff
def speckle(im,center,ref):
    # 反向合成仿射配准。零均值、单位范数归一化后，把亮度增益与平移对亮度的影响分开。
    middle=np.rint(center).astype(int)
    x,y=middle
    patch=im[y-51:y+52,x-51:x+52].astype(float)
    from scipy.ndimage import map_coordinates,spline_filter
    coeff=spline_filter(patch,order=3)
    target,ps,inv=ref
    M=np.eye(3)
    M[:2,2]=center-middle
    for it in range(30):
        dst=M[:2]@ps
        if abs(dst).max()>48:raise ArithmeticError('散斑超出采样区域')
        gray=map_coordinates(coeff,dst[::-1]+51,order=3,prefilter=False)
        gray-=gray.mean()
        gray/=np.linalg.norm(gray)
        delta=inv@(gray-target)
        W=np.eye(3)
        W[:2]+=delta.reshape(2,3)
        if np.max(abs(delta.reshape(2,3)@ps))<1.e-4:
            r=float(target@gray)
            if r<.95 or not np.isfinite(M).all():raise ArithmeticError(f'散斑归一化相关不足 {r}')
            return middle+M[:2,2],r
        M=M@np.linalg.inv(W)
    raise ArithmeticError('仿射配准不收敛')
def template(ref):
    img=ref.astype(float)
    yy,xx=np.mgrid[-40:41,-40:41]
    ps=np.array([xx.ravel(),yy.ravel(),np.ones(xx.size)])
    f=img[1:-1,1:-1].ravel().copy()
    f-=f.mean()
    length=np.linalg.norm(f)
    f/=length
    dy,dx=(q[1:-1,1:-1].ravel() for q in np.gradient(img))
    J=np.concatenate([ps*dx,ps*dy]).T
    J-=J.mean(0)
    J-=np.outer(f,f@J)
    return f,ps,np.linalg.pinv(J/length)
def measure_frame(item):
    file,rough,ref=item
    start=perf_counter()
    at=now()
    im=cv2.imread(str(file),0)
    if im is None or im.shape!=(1080,1440):raise IOError(file)
    decoded=perf_counter()
    a=saddle(im,rough[0])
    b,diff=ring(im,rough[1])
    c,r=speckle(im,rough[2],ref)
    end=perf_counter()
    return np.stack([a,b,c]),diff,r,decoded-start,end-decoded,at,now()
def quality(pos,ref):
    def metrics(err):
        d=np.linalg.norm(err,axis=-1)
        return dict(valid=int(np.isfinite(d).sum()),within_1=int((d<=1).sum()),median=float(np.median(d)),p95=float(np.percentile(d,95)),
                rmse=float(np.sqrt(np.mean(d*d))),maximum=float(np.max(d)))
    diff=pos-ref
    return {name:dict(absolute_px=metrics(diff[:,k]),displacement_px=metrics(diff[:,k]-diff[0,k])) for k,name in enumerate(NAMES)}
def analyze(src,log):
    with log.stage('load'):
        files=sorted(BOARD.glob('Pic_*.bmp'))
        rough=np.load(src/'tracks.npz')
        ids,t=rough['frame'],rough['t']
        xy=rough['online']
        assert np.array_equal(ids,[int(p.stem.split('-')[1]) for p in files])
        assert xy.shape==(2019,3,2) and rough['online_visible'].all()
        u,v=rough['initial'][2].astype(int)
        init=template(cv2.imread(str(files[0]),0)[v-41:v+42,u-41:u+42].copy())
        boot=json.loads((src/'recognition_complete.json').read_text())
        assert len(files)==boot['frames']
        save(log.out/'configuration.json',dict(initializer=src.name,query='online',gray_initial=[int(u),int(v)],units='px',calibration='首帧棋盘面积内仿射，平面假设不提供独立深度'))
    with log.stage('recognition'):
        start=perf_counter()
        rows=[]
        with ThreadPoolExecutor(4) as pool:
            for n,row in enumerate(pool.map(measure_frame,zip(files,xy,itertools.repeat(init))),1):
                rows.append(row)
                log.status['completed_images']=n
                if n%128==0 or n==len(ids):
                    log.update(frame=int(ids[n-1]))
                    print(now(),n,round(n/(perf_counter()-start),2))
        elapsed=perf_counter()-start
        total=elapsed+boot['wall_seconds']
        pos=np.array([r[0] for r in rows])
        assert pos.shape==(2019,3,2) and np.isfinite(pos).all()
        table(log.art/'原图测量时间.csv','图片名,相机,帧号,原始时间戳,相对时间_秒,处理开始_北京时间,测量就绪_北京时间,读图_秒,测量_秒'.split(','),
              ([p.name,'single',ids[i],p.name[4:21],t[i],rows[i][-2],rows[i][-1],rows[i][3],rows[i][4]] for i,p in enumerate(files)))
        save(log.out/'recognition_complete.json',dict(frames=len(ids),identified=int(pos.shape[0]*pos.shape[1]),seconds=elapsed,
             coarse_seconds=boot['wall_seconds'],total_seconds=total,aggregate_fps=len(ids)/total,
             minimum_correlation=min(r[2] for r in rows),maximum_nonconcentricity_px=max(r[1] for r in rows),note='两阶段串行实测，包含两次读取，模型加载和导出另计。窗口首报及时间在初始化版本保存。'))
        log.update(recognition_complete=True)
    with log.stage('coordinate'):
        # 世界平面由首帧棋盘定义，X 沿横格，Y 沿负纵格，Z 朝向相机。
        # 校准单位为棋盘一格，Z=0 完全来自平面假设，独立深度始终空缺。
        grid=np.load(LAB/'work/target/corners.npz')
        assert np.array_equal(grid['frame'],ids)
        A=np.linalg.lstsq(np.column_stack([POINTS,np.ones(len(POINTS))]),grid['xy'][0],rcond=None)[0]
        B=np.linalg.inv(A[:2])@np.diag([1.,-1.])
        residual=np.linalg.norm(np.c_[POINTS,np.ones(len(POINTS))]@A-grid['xy'][0],axis=1)
        plane=np.zeros((*pos.shape[:2],3))
        plane[:,:,:2]=(pos-pos[0,0])@B
        np.savez(log.art/'target.npz',frame=ids,t=t,pos=pos,plane=plane,origin=pos[0,0],basis=B)
        save(log.art/'坐标系.json',dict(origin=pos[0,0].tolist(),map=B.tolist(),check_rms_px=float(np.sqrt(np.mean(residual**2))),
            rule='首帧角点作原点，X 朝棋盘右，Y 朝棋盘上。假设运动平面平行于像面，格长不明，不能换算为米。Z=0 仅为约束。',measured_depth=False))
    with log.stage('export'):
        displacement=pos-pos[0]
        columns='图片名,相机,帧号,原始时间戳,相对时间_秒,图案,识别状态,原图x_top,原图y_top,水平位移向右_px,竖直位移向上_px,平面X_格,平面Y_格,假设Z_格,独立深度_m,三维属性,内外中心差_px,散斑相关系数'.split(',')
        detail=log.art/'三种标记点坐标明细.csv'
        table(detail,columns,([p.name,'single',ids[i],p.name[4:21],t[i],name,1,*pos[i,k],displacement[i,k,0],-displacement[i,k,1],*plane[i,k],'','平行平面假设',rows[i][1] if k==1 else '',rows[i][2] if k==2 else ''] for i,p in enumerate(files) for k,name in enumerate(NAMES)))
        log.update(export_complete=True)
    with log.stage('verification'):
        # 所有测量均已落盘。此时才引入独立的三个 MAT 参考坐标。
        paths,frame,time_s,old,ref=inputs()
        assert paths==files and np.array_equal(frame,ids) and np.allclose(t,time_s)
        assert not np.count_nonzero(plane[...,2])
        report={'current':quality(pos,ref),'CoTracker3_first':quality(xy,ref),'CoTracker3_final':quality(rough['xy'],ref),'prior':quality(old,ref)}
        save(log.out/'quality.json',report)
        with detail.open(encoding='utf-8-sig') as f:result=list(csv.DictReader(f))
        assert len(result)==6057
        for j,r in enumerate(result):
            i,k=divmod(j,3)
            assert int(r['帧号'])==ids[i] and r['原始时间戳']==files[i].name[4:21] and r['图案']==NAMES[k] and r['识别状态']=='1'
            assert [float(r[v]) for v in ('原图x_top','原图y_top')]==pos[i,k].tolist()
            assert not r['独立深度_m']
        table(log.art/'逐帧参考偏差.csv','帧号,相对时间_秒,图案,参考x_top,参考y_top,距离_px,位移偏差_px'.split(','),
              ([ids[i],t[i],name,*ref[i,k],np.linalg.norm(pos[i,k]-ref[i,k]),np.linalg.norm(displacement[i,k]-(ref[i,k]-ref[0,k]))] for i in range(len(ids)) for k,name in enumerate(NAMES)))
        save(log.out/'verification_complete.json',dict(passed=len(result)+3,failed=0,reference='MAT 文件，棋盘从一基转换至零基，其他两点沿用零基。'))
    return report['current']
if __name__=='__main__':
    with Session('v7.5','三点原图测量',2019,'frame_000414-frame_002432') as log:
        print(analyze(Path(sys.argv[1]),log))
