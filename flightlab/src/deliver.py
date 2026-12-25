"""逐帧导出。直接三角测量、刚体拟合和单视角定位分开记录。"""
from recording import *
from body import *
from eval_marks import validation
def validrow(a):
    return [float(z) if np.isfinite(z) else '' for z in a]
def export(log,y,poses,sensitivity,X,T,P,outline=None,coordinate_source='heatmap_gray_edge'):
    stamp,rel=ticks()
    times=timing()
    direct,err=triangulate(y.transpose(0,2,1,3),T,P)
    rows=[];status=[];xy=[];xyz=[];records=[];hist=[]
    fitted=np.full_like(direct,np.nan)
    re=np.full((len(FRAMES),4,4),np.nan)
    eulers=np.full((len(FRAMES),3),np.nan)
    ok_pose=np.isfinite(poses).all((1,2))
    visible=np.isfinite(y[:,:,:,0])
    nviews=visible.any(-1).sum(-1)
    ntri=visible.sum(1)
    border=np.zeros(len(FRAMES),bool) if outline is None else np.asarray(outline,bool)
    if border.shape!=ok_pose.shape or (border&~ok_pose).any():raise ValueError("轮廓姿态标记不一致")
    for i,frame in enumerate(FRAMES):
        how='缺失'
        if ok_pose[i]:
            fitted[i]=rigid(X,poses[i])
            eulers[i]=angles(poses[i])
            pred,depth=project(fitted[i],T,P)
            if border[i]:
                how='机体轮廓测量'
            else:
                re[i]=np.linalg.norm(pred.transpose(1,0,2)-y[i],axis=-1)
                how='多机刚体拟合' if nviews[i]>1 else '单机已知构型PnP'
        for c,cam in enumerate(CAMS):
            hist.append([cam,frame,stamp[i,c],rel[i,c],files(cam,frame).name])
            for m,name in enumerate(MARKS):
                ok=visible[i,c,m]
                p,q=validrow(y[i,c,m])
                reason='' if ok else 'missing_or_ambiguous'
                rows.append([cam,frame,stamp[i,c],name,m+1,bool(ok),p,q,coordinate_source if ok else '',log.version])
                status.append([cam,frame,stamp[i,c],name,bool(ok),'accepted' if ok else 'unconfirmed',reason,log.version])
                xy.append([files(cam,frame).name,cam,m+1,name,['左主翼','右主翼','左尾翼','右尾翼'][m],int(ok),'accepted' if ok else 'unconfirmed',
                           p,2999-q if ok else '',p,q,int(ok),reason,rel[i,c],stamp[i,c]])
        for m,name in enumerate(MARKS):
            e=err[i,m]
            maxerr=float(np.max(e[np.isfinite(e)])) if np.isfinite(e).any() else ''
            xyz.append([frame,times[i],name,m+1,ntri[i,m],*validrow(direct[i,m]),maxerr,*validrow(fitted[i,m]),how])
        ev=re[i][visible[i]]
        records.append([frame,times[i],*stamp[i],how,int(nviews[i]),int(visible[i].sum()),int(np.isfinite(direct[i,:,0]).sum()),
                       *validrow(poses[i,:,3]),*validrow(eulers[i]),float(np.sqrt(np.mean(ev**2))) if len(ev) and ok_pose[i] and not border[i] else '',
                       *validrow(sensitivity[i,3:]*1000)])
    table(log.out/(log.prefix+'_坐标明细.csv'),'camera,frame,timestamp,identity,point_number,identified,x_top,y_top,coordinate_source,model_quality'.split(','),rows)
    table(log.out/(log.prefix+'_识别结果.csv'),'camera,frame,timestamp,identity,identified,state,reason,model_quality'.split(','),status)
    table(log.art/'四点坐标明细.csv','图片名,相机,标记编号,物理身份,身份名称,识别状态,状态,x_像素,y_像素,原图x_top,原图y_top,中心可确认,原因,相对时间_秒,原始时间戳'.split(','),xy)
    table(log.art/'采集时间.csv','相机,帧号,原始时间戳,相对时间_秒,图片名'.split(','),hist)
    table(log.art/'飞机四点三维坐标.csv','帧号,相对时间_秒,身份,标记编号,观测相机数,三角测量X_m,三角测量Y_m,三角测量Z_m,最大重投影误差_px,刚体X_m,刚体Y_m,刚体Z_m,位姿来源'.split(','),xyz)
    table(log.art/'飞机位置与姿态.csv',['帧号','相对时间_秒',*[c+'_原始时间戳' for c in CAMS],'来源','白点相机数','识别点数','直接重建点数','X_m','Y_m','Z_m','横滚角_deg','俯仰角_deg','偏航角_deg','刚体重投影RMSE_px','X灵敏度_mm每px','Y灵敏度_mm每px','Z灵敏度_mm每px'],records)
    model={4:'SIMPLE_RADIAL',5:'RADIAL'}[P.shape[1]]
    table(log.art/'相机参数.csv','相机,模型,f_px,cx_px,cy_px,k1,k2,中心X_m,中心Y_m,中心Z_m'.split(','),[[c,model,*P[i,:4],camera(P[i])[1][1],*centers(T)[i]] for i,c in enumerate(CAMS)])
    save(log.art/'相机内外参.json',{c:dict(model=model,R=T[i,:,:3].tolist(),t_m=T[i,:,3].tolist(),center_m=centers(T)[i].tolist(),K=camera(P[i])[0].tolist(),distortion=camera(P[i])[1].tolist()) for i,c in enumerate(CAMS)})
    np.savez(log.art/'world.npz',xyz=direct,fitted=fitted,euler=eulers,stamp=stamp,t=times,reprojection=err,pose_error=re,outline=border)
    save(log.out/'export_complete.json',dict(frames=len(records),observations=len(rows),identified=int(visible.sum()),
         pose=int(ok_pose.sum()),multiview_pose=int((ok_pose&~border&(nviews>=2)).sum()),single_camera_pose=int((ok_pose&~border&(nviews==1)).sum()),
         outline_pose=int(border.sum()),direct_points=int(np.isfinite(direct[...,0]).sum()),tri_error_px=stats(err),fit_error_px=stats(re)))
def verify(log,y,pose):
    ts,rel=ticks()
    ok=np.isfinite(pose[:,0,0])
    R=pose[ok,:,:3]
    assert np.allclose(R@R.transpose(0,2,1),np.eye(3),atol=1e-7)
    assert np.allclose(np.linalg.det(R),1.)
    world=np.load(log.art/'world.npz')
    np.testing.assert_array_equal(ts,world['stamp'])
    assert np.all(np.diff(world['t'])>0) and np.all(np.diff(rel,axis=0)>0)
    assert not np.isfinite(world['xyz'][(np.isfinite(y[:,:,:,0]).sum(1)<2)]).any()
    assert np.all(np.isnan(world['fitted'][~ok]))
    assert np.all(np.isfinite(world['euler'][ok]))
    spec=[(log.out/(log.prefix+'_坐标明细.csv'),11776),(log.out/(log.prefix+'_识别结果.csv'),11776),(log.out/(log.prefix+'_运行时间.csv'),2944),
          (log.art/'四点坐标明细.csv',11776),(log.art/'飞机位置与姿态.csv',736),(log.art/'飞机四点三维坐标.csv',2944),(log.art/'采集时间.csv',2944)]
    for p,n in spec:
        with p.open(encoding='utf-8-sig') as file:
            a=list(csv.reader(file))
            assert len(a)==n+1 and all(len(v)==len(a[0]) for v in a)
    with spec[0][0].open(encoding='utf-8-sig') as file:
        for j,r in enumerate(csv.DictReader(file)):
            i,c,k=j//16,j//4%4,j%4
            assert int(r['timestamp'])==ts[i,c] and r['camera']==CAMS[c] and int(r['frame'])==FRAMES[i] and r['identity']==MARKS[k]
            if np.isfinite(y[i,c,k,0]):
                assert [float(r['x_top']),float(r['y_top'])]==y[i,c,k].tolist()
            else:assert not r['x_top'] and not r['y_top']
    save(log.out/'verification_complete.json',dict(status='complete',passed=7+len(spec)+len(y)*16,failed=0,accuracy_verified=False,scope='结构、时间戳、逐行坐标、旋转矩阵和缺失约束。未作独立物理真值标定。'))
