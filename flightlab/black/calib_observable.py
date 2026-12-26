"""只读既有暗峰和当前帧对应，核验稀疏位姿的观测约束。所有反例仅供诊断，不写回跟踪结果。"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from itertools import combinations
from scipy.optimize import least_squares,linear_sum_assignment
from scipy.spatial.transform import Rotation
from black_pool import Pool
from black_replay import Policy
from calib_scene import CAMS,FRAMES,VAL,points,centers,session,save,write_table
from calib_optics import camera_frame,distortion,project,cross_product
from rigid_bundle import ensure_rotation,transform

def plane(body):
    origin=body.mean(0)
    _,s,V=np.linalg.svd(body-origin,full_matrices=False)
    if len(s)<3 or s[1]<=np.finfo(float).eps*len(body)*s[0]:
        raise ValueError('可见身份不能构成非共线三角形')
    V[2]=np.cross(V[0],V[1])
    return origin,V,s/np.sqrt(len(body))

def spin(v):
    # 旋转向量的左雅可比，包括零向量极限。
    a=np.linalg.norm(v)
    W=cross_product(v[None])[0]
    s=.5*np.sinc(a/(2*np.pi))**2
    t=(1.-np.sinc(a/np.pi))/(a*a) if a>1.e-4 else (1./6.-a*a/120.)
    return np.eye(3)+s*W+t*W@W

def values(B,c,k,T,P,H,origin):
    R=H[:,:3]
    v=(B[k]-origin)@R.T
    X=v+H[:,3]+R@origin
    V=(T[c,:,:3]@X[...,None])[...,0]+T[c,:,3]
    pred,G,_=distortion(V,P[c],True)
    A=G@T[c,:,:3]
    J=np.concatenate((-A@cross_product(v),A),-1)
    return pred,J,V[:,2]

def information(J):
    m=J.reshape(-1,6)
    rank=np.linalg.matrix_rank(m) if len(m) else 0
    if rank<6:return int(rank),np.nan,np.nan,np.full(3,np.nan)
    # 奇异值分解得到完整六维协方差，再取边际量，不能固定其余自由度以人为降低误差。
    _,s,V=np.linalg.svd(m,full_matrices=False)
    S=(V.T/s**2)@V
    a,v=np.linalg.eigh(S[:3,:3])
    t=np.linalg.eigvalsh(S[3:,3:])
    return 6,np.degrees(np.sqrt(a[-1])),1000*np.sqrt(t[-1]),v[:,-1]

def local_fit(B,c,k,x,T,P,H,axis=None):
    # 角度和位移仅在当前时刻拟合。指定 axis 时固定绕该轴的翻面量，放开另外两角和三平移。
    offset=B[k].mean(0)
    p=H[:,:3]@offset+H[:,3]
    basis=np.eye(3) if axis is None else axis
    def decode(q):
        phi=basis@q[:-3]
        R=Rotation.from_rotvec(phi).as_matrix()@H[:,:3]
        return np.column_stack((R,p+q[-3:]-R@offset)),phi
    def fun(q):
        A,_=decode(q)
        return (values(B,c,k,T,P,A,offset)[0]-x).ravel()
    def jac(q):
        A,phi=decode(q)
        J=values(B,c,k,T,P,A,offset)[1].reshape(-1,6)
        return np.column_stack((J[:,:3]@spin(phi)@basis,J[:,3:]))
    dof=basis.shape[1]+3
    if 2*len(x)<dof:return None
    result=least_squares(fun,np.zeros(dof),jac=jac,method='lm',max_nfev=80,x_scale='jac')
    if not result.success or np.linalg.matrix_rank(result.jac)<dof:return None
    A,_=decode(result.x)
    if np.any(values(B,c,k,T,P,A,offset)[2]<=0):return None
    return A,float(2*result.cost)

def alternative_ippe(B,c,k,x,T,P,H):
    # 单机平面双解只提供初始分支，比较使用原始非平面三维点和所有相机的同一批像素。
    candidates=[]
    for cam in np.unique(c):
        m=c==cam
        if m.sum()<4:continue
        O,U,_=plane(B[k[m]])
        y=(B[k[m]]-O)@U.T
        y[:,2]=0
        rays=points(x[m],P[cam])
        count,rvecs,tvecs,*_=cv2.solvePnPGeneric(np.ascontiguousarray(y),np.ascontiguousarray(rays),np.eye(3),np.zeros(5),flags=cv2.SOLVEPNP_IPPE)
        for j in range(count):
            R=T[cam,:,:3].T@Rotation.from_rotvec(rvecs[j].ravel()).as_matrix()@U
            t=T[cam,:,:3].T@(tvecs[j].ravel()-T[cam,:,3])-R@O
            pose=np.column_stack([R,t])
            if not np.isfinite(pose).all():continue
            sol=local_fit(B,c,k,x,T,P,pose)
            if sol is not None:
                a=np.degrees(Rotation.from_matrix(sol[0][:,:3]@H[:,:3].T).magnitude())
                candidates.append((int(cam),int(j),a,sol[1]))
    return candidates

def challenge(B,c,k,x,T,P,H,sparse):
    # 全局物点换标时，各机中同一身份同时换名。每次使用相同的原始暗峰，无遗漏，无补点。
    labels,inv=np.unique(k,return_inverse=True)
    if not np.isin(labels,sparse).all():raise ValueError('诊断仅接受稀疏构型内部的对应')
    pv=project(transform(H,B[sparse]),T,P)[0]
    cost=np.zeros((len(labels),len(sparse)))
    np.add.at(cost,inv,((pv[:,c].transpose(1,0,2)-x[:,None])**2).sum(2))
    row,col=linear_sum_assignment(cost)
    best=cost[row,col].sum()
    # 在固定姿态下，禁用每条最优边得到不同注入映射的精确第二低代价。
    other=[]
    for a,b in zip(row,col):
        C=cost.copy();C[a,b]=np.inf
        v,w=linear_sum_assignment(C)
        other.append(C[v,w].sum())
    gap=float(min(other)-best)
    maps=[]
    for a in labels:
        for b in sparse:
            if b==a or (b in labels and b<a):continue
            z=k.copy();z[k==a]=b;z[k==b]=a
            sol=local_fit(B,c,z,x,T,P,H)
            if sol is None:maps.append((int(a),int(b),np.nan,np.nan));continue
            m=np.degrees(Rotation.from_matrix(sol[0][:,:3]@H[:,:3].T).magnitude())
            maps.append((int(a),int(b),sol[1],m))
    return best,gap,maps

def investigate(args,out):
    with np.load(args.result,allow_pickle=False) as data:
        f=data['frames']
        np.testing.assert_array_equal(f,FRAMES[~VAL])
        H,obs,ids,T,P,B,route,status,amb=(data[k] for k in ('pose','obs','ids','T','P','body','route','status','ambiguous'))
    with np.load(args.reference,allow_pickle=False) as data:
        S=data['sparse']
        for name,value in [('body',B),('T',T),('P',P)]:np.testing.assert_array_equal(data[name],value)
    camera_frame(T,P)
    if len(T)!=len(CAMS) or len(set(S.tolist()))!=len(S) or np.min(S)<0 or np.max(S)>=len(B):raise ValueError('稀疏身份或机位列表异常')
    pool=Pool(args.static,mode='development')
    checked=pool.validate(f,ids,obs)
    dark=pool.dark_corr>Policy().correlation
    windows=args.interval
    requested=np.unique(np.concatenate([np.arange(i,j+1) for i,j in windows]))
    if not len(requested) or not np.isin(requested,f).all():raise ValueError('指定时段必须全在开发数据内')
    selected=np.flatnonzero(np.isin(f,requested))
    O,V,spread=plane(B[S]);origin=B.mean(0)
    cameras=centers(T)
    save(out/'输入.json',dict(result=str(args.result.resolve()),reference=str(args.reference.resolve()),static=str(args.static.resolve()),
        cameras=list(CAMS),frames=requested.tolist(),validated=checked,sparse=S.tolist(),sparse_rms_mm=(1000*spread).tolist(),
        plane_normal=V[-1].tolist(),centroid=origin.tolist(),noise='每像素坐标独立标准差1px，仅评估给定相机、几何和身份的局部信息，不代表实际姿态真值误差。',
        convention='面法向按稀疏构型主成分建立，正负仅为代数符号。翻面反例固定绕可见身份长轴旋转180度，放开另两个旋转及三平移。'))
    detail=[];view=[];points_out=[];challenges=[];ippe=[];flips=[]
    fisher=np.full((len(selected),6,6),np.nan)
    for slot,i in enumerate(selected):
        frame=int(f[i]);h=H[i];ik=ids[i]
        current=ik>=0
        c,k=np.nonzero(current)
        x=obs[i,c,k]
        g=np.unique(k)
        raw=[pool.select(frame,cameras=(j,),mask=dark) for j in range(len(T))]
        if not np.isfinite(h).all():
            if len(k) or not np.isnan(h).all():raise ValueError('测量与未解状态不符')
            for j in range(len(T)):view.append([frame,CAMS[j],len(raw[j]),0,0]+['']*9)
            detail.append([frame,route[i],status[i],0,0,0,0,0,0]+['']*13)
            continue
        ensure_rotation(h[:,:3])
        pred,J,depth=values(B,c,k,T,P,h,origin)
        if np.any(depth<=0):raise ValueError('存在负深度实测')
        err=np.linalg.norm(pred-x,axis=1)
        rank,deg,mm,direction=information(J)
        F=J.reshape(-1,6).T@J.reshape(-1,6)
        fisher[slot]=F
        center=origin@h[:,:3].T+h[:,3]
        ref=O@h[:,:3].T+h[:,3];normal=h[:,:3]@V[-1]
        o,U,s=plane(B[g]);axis=h[:,:3]@U[0]
        sparse_only=bool(np.isin(g,S).all())
        min_rank=6;camera_worst=0.
        for j in range(len(T)):
            a=c==j
            if not a.any():
                view.append([frame,CAMS[j],len(raw[j]),0,0]+['']*9);continue
            m=~a
            nr,nd,nm,_=information(J[m]);min_rank=min(min_rank,nr)
            if nr==6:camera_worst=max(camera_worst,nd)
            ht=(cameras[j]-ref)@normal
            z=np.r_[np.cross(normal,cameras[j]-center),-normal]
            sigma=np.sqrt(z@np.linalg.solve(F,z)) if rank==6 else np.nan
            left=local_fit(B,c[m],k[m],x[m],T,P,h) if nr==6 else None
            med=mx=np.nan
            if left is not None:
                test=values(B,c[a],k[a],T,P,left[0],origin)
                if np.all(test[2]>0):
                    y=np.linalg.norm(test[0]-x[a],axis=1)
                    med,mx=np.median(y),np.max(y)
            view.append([frame,CAMS[j],len(raw[j]),a.sum(),np.isin(k[a],S).sum(),np.median(err[a]),np.max(err[a]),
                ht/np.linalg.norm(cameras[j]-ref),ht/sigma,nr,nd,nm,med,mx])
        detail.append([frame,route[i],status[i],len(k),len(g),np.count_nonzero(current.sum(0)>=2),np.isin(k,S).sum(),
            np.count_nonzero(amb[i]&current),rank,deg,mm,np.abs(axis@direction),*list(1000*s),np.median(err),np.max(err),
            min_rank,camera_worst if min_rank==6 else np.nan,int(sparse_only),np.linalg.norm(np.cross(axis,normal)),np.count_nonzero(current.sum(1))])
        if not sparse_only:continue
        nominal=local_fit(B,c,k,x,T,P,h)
        if nominal is None:raise ArithmeticError(('原身份独立求解失败',frame))
        h0,cost0=nominal
        pole=h0[:,:3]@U[0]
        reverse=2*pole[:,None]*pole[None,:]-np.eye(3)
        R=reverse@h0[:,:3]
        flipped=np.column_stack((R,h0[:,3]+h0[:,:3]@o-R@o))
        flip=local_fit(B,c,k,x,T,P,flipped,h0[:,:3]@U[1:].T)
        fixed,gap,maps=challenge(B,c,k,x,T,P,h0,S)
        for a,b,cost,angle in maps:challenges.append([frame,a,b,cost0,cost,cost-cost0,angle])
        cand=alternative_ippe(B,c,k,x,T,P,h0)
        for a,b,angle,cost in cand:ippe.append([frame,CAMS[a],b,angle,cost0,cost,cost-cost0])
        finite=[m for m in maps if np.isfinite(m[2])]
        low=min(finite,key=lambda a:a[2]) if finite else [None,None,np.nan,np.nan]
        flips.append([frame,len(k),cost0,np.nan if flip is None else flip[1]-cost0,
            fixed-cost0,gap,len(maps),len(finite),low[0],low[1],low[2]-cost0,low[3]])
        for key in g:
            a=k==key;m=~a
            nr,nd,nm,_=information(J[m])
            left=local_fit(B,c[m],k[m],x[m],T,P,h0) if nr==6 else None
            for z in np.flatnonzero(a):
                j=c[z]
                alt=raw[j][~np.isin(pool.candidate_id[raw[j]],ik[j])]
                d0=distance=best=np.nan
                if left is not None:
                    y,_,depth=values(B,c[z:z+1],k[z:z+1],T,P,left[0],origin)
                    if depth[0]>0:
                        d0=np.linalg.norm(y[0]-x[z])
                        if len(alt):
                            dist=np.linalg.norm(pool.xy[alt]-y[0],axis=1)
                            ix=np.argmin(dist)
                            best=pool.candidate_id[alt[ix]];distance=dist[ix]
                points_out.append([frame,int(key),CAMS[j],int(ik[j,key]),err[z],nr,nd,nm,d0,best,distance])
    np.savez(out/'位姿信息矩阵.npz',frames=f[selected],fisher=fisher)
    write_table(out/'逐帧.csv','帧,路径,状态,观测,身份,多机身份,稀疏观测,有争议观测,秩,最弱角度标准差_deg,质心最弱方向标准差_mm,最弱旋转与可见长轴余弦,可见长轴_mm,可见次轴_mm,可见厚度_mm,中位_px,最大_px,逐机留出最小秩,留机最弱角度_deg,全为稀疏身份,长轴与面法向正弦,有观测机位数',detail)
    write_table(out/'逐机.csv','帧,机位,候选数,观测,稀疏观测,中位_px,最大_px,参考面有符号余弦,相机与平面有符号距离除以标准差,剔除此机后秩,余机最弱角度_deg,余机最弱方向_mm,固定身份留机中位_px,固定身份留机最大_px',view)
    write_table(out/'稀疏身份留出.csv','帧,身份,机位,全局实测编号,原误差_px,余下秩,余下最弱角度_deg,余下质心标准差_mm,完整留身份_px,最近未指派暗峰编号,最近未指派暗峰距离_px',points_out)
    write_table(out/'稀疏面歧义.csv','帧,观测,原身份平方和,翻面平方和增量,固定姿态最佳换标增量,固定姿态第二优差,试探换标数,解出数,最优换前,最优换后,重估后最低换标增量,换标转角_deg',flips)
    write_table(out/'同像素换标反例.csv','帧,原身份,替换或对调身份,原代价,试探代价,差值,相对角度_deg',challenges)
    write_table(out/'平面双解复核.csv','帧,初始机位,分支,相对角度_deg,原代价,试探代价,差值',ippe)
    print('全部核查',checked,'指定帧数',len(detail),'可解',sum(t[3]>0 for t in detail),'稀疏',len(flips),'换标试探',len(challenges),flush=True)
    for row in flips:
        print(row[0],'翻面增量',round(row[3],2),'换标候选',row[8],row[9],'代价差',round(row[10],2),'转角',round(row[11],2),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('result',type=Path);cli.add_argument('reference',type=Path);cli.add_argument('static',type=Path)
    cli.add_argument('--interval',type=int,nargs=2,action='append',required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    with session('稀疏面几何检验',args.output) as out:investigate(args,out)
