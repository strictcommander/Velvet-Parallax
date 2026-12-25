"""仅用可跟踪纹理估计相机组相对于机体的六自由度变换。输出与正面白点测量分开。"""
from natural import *
def detect_files():
    parts=[]
    for path in sorted((LAB/'natural/results').glob('*/pipeline_complete.json')):
        parts.extend(sorted((path.parent/'artifacts').glob('BC*.npz')))
    return parts
def feature_sets(files,trainlen=18,rmse=2.0):
    A,T,P,y,X=load_case()
    views=np.isfinite(y[...,0]).any(2).sum(1)
    used={}
    for file in files:
        d=np.load(file)
        seq=d['frame'];uv=d['points']
        k=int(d['block']); c=int(d['camera'])
        n0,edge,n1,inc,pair=BLOCKS[k]
        I=seq-FIRST
        # 以连续已识别的多机条件作为标定依据，遮挡边界额外保留至少十帧。
        candidates=np.flatnonzero((views[I]>=2)&((edge-seq)*inc>=10)&np.isfinite(A[I,0,0]))
        if len(candidates)<5:continue
        mask=candidates[:trainlen]
        labels=np.flatnonzero(np.isfinite(uv[mask]).all((0,2)))
        if not len(labels):continue
        p,e,condition=fit_landmarks(uv[mask][:,labels],I[mask],A,T,P,c)
        rms=np.sqrt((e*e).mean(0))
        good=(abs(p[:,0]+.10)<.45)&(abs(p[:,1])<.58)&(abs(p[:,2])<.09)&(rms<rmse)&(condition<1.e5)
        if not good.any():continue
        used[k,c]=(seq,uv[:,labels[good]],p[good],rms[good],labels[good],seq[mask])
    return used
def cameras(T,P):
    return ([pc.Rigid3d(t) for t in T],
        [pc.Camera(camera_id=c+1,width=4096,height=3000,model='RADIAL',params=p+[0,.5,.5,0,0]) for c,p in enumerate(P)])
def solve_pose(views,cams,options):
    if not views:return None
    uv=np.concatenate([r[1] for r in views])
    spatial=np.concatenate([r[2] for r in views])
    ids=np.concatenate([np.repeat(c,len(v)) for c,v,_ in views])
    if len(uv)<6 or len(np.unique(ids))<2:return None
    out=pc.estimate_and_refine_generalized_absolute_pose(np.ascontiguousarray(uv+.5),spatial,ids.tolist(),*cams,options)
    if out is None:return None
    m=out['inlier_mask']
    if m.sum()<6:return None
    A=out['rig_from_world'].matrix()
    X=spatial[m]
    C=np.bincount(ids[m],minlength=4)
    widths=np.linalg.svd(X-X.mean(0),compute_uv=False)/np.sqrt(len(X))
    return A,C,widths,len(uv),X,ids[m],uv[m]
def series(used,start,stop,allowed,px=4.):
    A,T,P,y,X=load_case()
    cams=cameras(T,P)
    candidates={n:[] for n in range(start,stop+1)}
    for (k,c),(seq,uv,x,e,_,_) in used.items():
        if k not in allowed:continue
        for n,obs in zip(seq,uv):
            if n not in candidates:continue
            valid=np.isfinite(obs[:,0])
            if valid.sum():candidates[n].append((c,obs[valid],x[valid]))
    options=pc.RANSACOptions()
    options.max_error=px;options.random_seed=19;options.min_num_trials=64;options.max_num_trials=1000
    sol={}
    for n,views in candidates.items():
        a=solve_pose(views,cams,options)
        if a is None:continue
        pose,counts,widths,population,Y,ids,uv=a
        p,z=project(rigid(Y,pose),T,P)
        residual=np.linalg.norm(p[np.arange(len(ids)),ids]-uv,axis=1)
        truth=A[n-FIRST]
        R=pose[:,:3]@truth[:,:3].T
        angle=np.degrees(np.arccos(np.clip((np.trace(R)-1)*.5,-1,1)))
        sol[n]=dict(pose=pose,angle=angle,position=np.linalg.norm(pose[:,3]-truth[:,3]),counts=counts,widths=widths,
                     total=population,reprojection=np.sqrt(np.mean(residual**2)))
    return sol
def compare_views(s,t,span):
    common=[n for n in span if n in s and n in t]
    distance=[];rotation=[]
    for n in common:
        x=s[n]['pose'];y=t[n]['pose']
        distance.append(np.linalg.norm(x[:,3]-y[:,3])*1000)
        rotation.append(np.degrees(np.arccos(np.clip((np.trace(x[:,:3]@y[:,:3].T)-1)*.5,-1,1))))
    return dict(common=len(common),mm=np.asarray(distance).tolist(),degrees=np.asarray(rotation).tolist(),frames=list(map(int,common)))
def diagnose(log,track):
    rows=[];models={};agreement=[];count=0
    A,T,P,y,X=load_case()
    print('features',[(a,b,len(v[2]),len(v[-1])) for (a,b),v in track.items()])
    for k,(l,r) in enumerate([(220,359),(697,781)]):
        dirs=[]
        for group in ([2*k],[2*k+1],[2*k,2*k+1]):
            name='window_'+str(k+1)+'_'+str(len(dirs)+1)
            with log.stage(name):
                a=series(track,l-10,r+10,group)
            mat=np.full_like(A,np.nan)
            for n,x in a.items():
                mat[n-FIRST]=x['pose']
                rows.append([name,n,'留出' if n<l or n>r else '遮挡',*x['counts'].tolist(),x['total'],x['reprojection'],*([] if np.isnan(x['position']) else [x['position']*1000,x['angle']])])
                if len(rows[-1])<11:rows[-1].extend(['',''])
            models[name]=mat
            count+=r-l+21
            log.update(completed_images=count)
            dirs.append(a)
            blind=[x for n,x in a.items() if l<=n<=r]
            val=[x for n,x in a.items() if (n<l or n>r)]
            print(group,'gap',len(blind),'held',stats(np.array([q['position']*1000 for q in val])),stats(np.array([q['angle'] for q in val])))
        agreement.append(compare_views(*dirs[:2],range(l,r+1)))
    with log.stage('export'):
        save(log.art/'双向一致性.json',agreement)
        table(log.art/'纹理姿态.csv','区间,帧号,用途,一机内点,二机内点,三机内点,四机内点,总候选,内点重投影RMSE_px,相对位置差_mm,相对转角差_deg'.split(','),rows)
        np.savez(log.art/'candidates.npz',**models)
        log.update(export_complete=True)
        for a in agreement:print(a['common'],np.median(a['mm']),np.median(a['degrees']))
if __name__=='__main__':
    with Session('texture_pose','纹理双向一致性',795,'two_windows') as log:diagnose(log,feature_sets(detect_files()))
