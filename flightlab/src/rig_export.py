"""将地面系五参数模型、仅训练时段的观测和非线性三角点导出为 COLMAP RADIAL。"""
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from scipy.spatial.transform import Rotation
import argparse,json,os
import numpy as np
import pycolmap as pc
from recording import ticks,now,save,addline
from tracks import LAB,ROOT,CAMS,MARKS,FRAMES,FIRST,files,validation_frames
from rig_evidence import triangulate,project,stats,scores,csvout,controls,control_errors,head_locations,head_pairs
def numbers(x):
    return ' '.join(format(float(t),'.17g') for t in x)
def encode(T):
    # COLMAP 为世界到相机的变换，四元数的标量在首位。
    q=Rotation.from_matrix(T[:,:3]).as_quat()
    return numbers(np.r_[q[3],q[:3],T[:,3]])
def write_text_model(root,T,P,obs):
    train=~validation_frames()
    selected=np.flatnonzero(train)
    xy=obs[selected].transpose(0,2,1,3)
    X,e=triangulate(xy,T,P)
    mask=np.isfinite(xy[...,0])
    enough=mask.sum(-1)>=2
    if not np.array_equal(enough,np.isfinite(X[...,0])):raise ValueError('训练点未全部完成三角化')
    original=pc.Reconstruction(LAB/'work/rig03/fixed/0')
    images=sorted(original.images.values(),key=lambda a:a.name)
    if [im.name for im in images]!=[cam+'.bmp' for cam in CAMS]:raise ValueError('相机结构不一致')
    text=root/'text'/'0'
    text.mkdir(parents=True)
    photos=root/'images'
    photos.mkdir()
    stamp,rel=ticks()
    coordinates=[];links=[];used=defaultdict(list);catalog={}
    max_delta=0.
    camera_order={}
    with (text/'cameras.txt').open('x') as cameras,(text/'images.txt').open('x') as poses,(text/'rigs.txt').open('x') as rigs,(text/'frames.txt').open('x') as frames:
        for c,im in enumerate(images):
            cam=CAMS[c];cid=im.camera_id;image_id=im.image_id
            camera_order[image_id]=c
            if not files(cam,FIRST).is_file():raise FileNotFoundError(cam)
            (photos/im.name).symlink_to(os.path.relpath(files(cam,FIRST),photos))
            p=P[c].copy()
            p[1:3]+=.5
            pose=encode(T[c])
            print(cid,'RADIAL 4096 3000',numbers(p),file=cameras)
            print(cid,1,'CAMERA',cid,file=rigs)
            print(image_id,cid,pose,1,'CAMERA',cid,image_id,file=frames)
            print(image_id,pose,cid,im.name,file=poses)
            items=[]
            seen=np.argwhere(mask[:,:,c])
            if len(seen)!=len(im.points2D):raise ValueError('COLMAP 原特征数不一致')
            for idx,(local,k) in enumerate(seen):
                i=int(selected[local])
                frame=int(FRAMES[i])
                uv=xy[local,k,c]
                key=uv+.5
                diff=np.max(np.abs(im.points2D[idx].xy-key))
                if diff>.0005:raise ValueError('与原工作库关键点顺序不一致')
                max_delta=max(max_delta,float(diff))
                point_id=int(4*i+k+1) if enough[local,k] else -1
                if point_id>0:used[point_id].append((int(image_id),idx))
                items.append(f'{numbers(key)} {point_id}')
                links.append([image_id,cid,cam,idx,point_id,frame,files(cam,frame).name,MARKS[k],int(k)+1,
                              int(stamp[i,c]),float(rel[i,c]),*uv,*key,int(mask[local,k].sum()),float(e[local,k,c]) if point_id>0 else ''])
            print(' '.join(items),file=poses)
    with (text/'points3D.txt').open('x') as pts:
        for local,k in np.argwhere(enough):
            i=int(selected[local]);frame=int(FRAMES[i])
            point_id=int(4*i+k+1)
            active=mask[local,k]
            xyz=X[local,k]
            error=float(e[local,k,active].mean())
            track=used[point_id]
            if len(track)!=active.sum():raise ValueError('轨迹引用数与相机数不一致')
            pairs=' '.join(f'{a} {b}' for a,b in track)
            # 白色是标记的显示色，四张相机占位图不用于采样颜色。
            print(point_id,numbers(xyz),'255 255 255',format(error,'.17g'),pairs,file=pts)
            catalog[point_id]=(xyz,error,track)
            coordinates.append([point_id,frame,MARKS[k],int(k)+1,float(rel[i].mean()),*xyz,len(track),error,
                                *[int(stamp[i,c]) if active[c] else '' for c in range(4)]])
    if set(used)!=set(catalog) or any(validation_frames()[row[5]-FIRST] for row in links):
        raise ValueError('保留块进入导出或轨迹引用错误')
    csvout(root,'关键点与采集时刻.csv','IMAGE_ID,CAMERA_ID,相机,POINT2D_IDX,POINT3D_ID,帧号,原始文件,物理身份,标记序号,原始时间戳,相对时间_秒,x_top,y_top,COLMAP_x,COLMAP_y,同点观测相机数,重投影_px',links)
    csvout(root,'训练点世界坐标.csv','POINT3D_ID,帧号,物理身份,标记序号,相对时间_秒,X_m,Y_m,Z_m,相机数,平均重投影_px,'+','.join(c+'_设备时间戳' for c in CAMS),coordinates)
    csvout(root,'时段划分.csv','帧号,用途,'+','.join(c+'_设备时间戳' for c in CAMS),
           ([int(frame),'训练' if train[i] else '保留',*stamp[i]] for i,frame in enumerate(FRAMES)))
    return camera_order,links,catalog,max_delta
def check_model(path,order,links,catalog,T,P):
    model=pc.Reconstruction(path)
    if model.num_reg_images()!=4 or model.num_cameras()!=4 or model.num_points3D()!=len(catalog):raise RuntimeError('重读模型数量不一致')
    for iid,c in order.items():
        im=model.images[iid]
        np.testing.assert_allclose(im.cam_from_world().matrix(),T[c],rtol=0,atol=1.e-11)
        p=im.camera.params.copy()
        p[1:3]-=.5
        np.testing.assert_allclose(p,P[c],rtol=0,atol=1.e-11)
        if im.camera.model_name!='RADIAL':raise ValueError('相机模型不是 RADIAL')
    for pid,(xyz,err,track) in catalog.items():
        point=model.points3D[pid]
        np.testing.assert_allclose(point.xyz,xyz,rtol=0,atol=1.e-11)
        if abs(point.error-err)>1.e-11:raise ArithmeticError('重投影记录不一致')
        refs={(elem.image_id,elem.point2D_idx) for elem in point.track.elements}
        if refs!=set(track):raise ValueError('轨迹与映射不一致')
    errors=[]
    for row in links:
        iid,cid,cam,idx,pid,frame=row[:6]
        im=model.images[iid]
        q=im.points2D[idx]
        if not np.allclose(q.xy,row[13:15],rtol=0,atol=1.e-10):raise ValueError('关键点坐标不一致')
        if pid==-1:
            if q.has_point3D():raise ValueError('单机观测被错误三角化')
            continue
        if q.point3D_id!=pid:raise ValueError('关键点与三维点引用不一致')
        p=im.cam_from_world()*model.points3D[pid].xyz
        if p[2]<=0:raise ArithmeticError('负深度')
        projected=im.camera.img_from_cam(p)
        delta=float(np.linalg.norm(projected-q.xy))
        if abs(delta-row[-1])>1.e-8:raise ArithmeticError('COLMAP 投影与自有实现不一致')
        errors.append(delta)
    return model,stats(errors)

def export(source):
    start=now()
    root=LAB/'work/rig_review'/('RADIAL_'+datetime.fromisoformat(start).strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir(parents=True)
    print(root,flush=True)
    log=root/'events.jsonl'
    def mark(stage,**more):
        addline(log,dict(at=now(),stage=stage,**more))
    mark('开始',source=str(source.relative_to(LAB)))
    model=np.load(source)
    T,P,W=model['T'],model['P'],model['ground']
    if T.shape!=(4,3,4) or P.shape!=(4,5):raise ValueError('要求四机 RADIAL 标定')
    y=np.load(LAB/'work/temporal_v81.npy')
    order,mapping,points,delta=write_text_model(root,T,P,y)
    mark('文本导出',points=len(points),links=len(mapping))
    text_model,text_metrics=check_model(root/'text/0',order,mapping,points,T,P)
    mark('文本重读校验')
    binary=root/'sparse/0'
    binary.mkdir(parents=True)
    text_model.write_binary(binary)
    _,binary_metrics=check_model(binary,order,mapping,points,T,P)
    if text_metrics['n']!=binary_metrics['n']:raise RuntimeError('两种格式的观测数不一致')
    for key in ('median','rms','p95','maximum'):
        np.testing.assert_allclose(text_metrics[key],binary_metrics[key],rtol=0,atol=1.e-10)
    mark('二进制重读校验')
    valid=validation_frames()
    m,_,_,_=scores(T,P,y[valid].transpose(0,2,1,3))
    control=control_errors(T,P,W,controls())
    rms=float(np.mean([a['rms_px']**2 for a in control])**.5)
    q,diag=head_locations()
    target=head_pairs(q,T,P)
    from geometry import centers,read_prior
    C=centers(T)
    prior=read_prior()
    external=[]
    for k in CAMS:
        a=prior[k]
        external.append(-np.asarray(a['R']).T@a['t']*a['meters_per_unit'])
    reference=[float(np.linalg.norm(external[i]-external[j])) for i,j in ((0,1),(2,3))]
    measured=[float(np.linalg.norm(C[i]-C[j])) for i,j in ((0,1),(2,3))]
    if abs(measured[0]-reference[0])>1.e-8:raise ValueError('尺度基准不一致')
    mark('独立复核',control_rms_px=rms)
    status=dict(started=start,finished=now(),pycolmap=pc.__version__,source=str(source.relative_to(LAB)),
                model='RADIAL',coordinate='地面内框中心为原点，Z 向上。米制以 PC01 相机对间距沿用 A306 为条件。',
                calibration_count=int((~valid).sum()),holdout_count=int(valid.sum()),views=4,points=len(points),keypoints=len(mapping),
                singletons=sum(1 for row in mapping if row[4]==-1),database_feature_max_difference_px=delta,
                camera_centers=C.tolist(),prior_pair_m=reference,scale_check_m=measured,
                check_pair_relative_difference=float(measured[1]/reference[1]-1.),target_pairs=target,
                fit_px=binary_metrics,held_block=m,floor_check_segments=control,floor_check_rms_px=rms,
                control_definition='只比较未参与解算的 PC01 胶带可见段；头部两面分别在各自机位对内部三角化。',
                structure_verified=True,independently_verified_physical_accuracy=False)
    save(root/'verification.json',status)
    rows=[
        '# 地面坐标系下的四机 COLMAP 标定',
        '',
        '用 COLMAP 打开 sparse/0 可读取二进制模型。text/0 保存同一模型的文本版。两种格式均已用 pycolmap 重新读入并逐点核对。',
        'images 下的四张图只代表四个真实机位。每张图的关键点来自多个时刻，不能直接叠到占位图上。请按“关键点与采集时刻.csv”的原始文件和帧号查询对应照片。',
        '同一物理点在不同帧分别建为独立空间点。POINT2D_IDX 从零起算。POINT3D_ID 为 -1 表示只有一路看到，不能完成独立三角测量。',
        '图像原始坐标从左上角像素中心 (0,0) 起算，COLMAP 坐标各加 0.5。相机按 f、cx、cy、k1、k2 的顺序给出。相机位姿将世界坐标变换至相机坐标。',
        '世界原点为地面胶带内框中心，X 沿内框首边，Z 朝上，Y 构成右手系。长度按旧标定的 PC01 相机间距换算为米，同日物理尺度尚无独立实测。',
        '时段划分表列出所有帧。每五个 16 帧时间块留出第三块。保留块只用于复核，不进入三维点云，也不产生训练关键点。',
        f'共有 {len(points)} 个训练三维点，{len(mapping)} 条原图观测。保留块重投影 P95 为 {m["reprojection"]["total"]["p95"]:.3f} 像素，留一机预测 P95 为 {m["held_camera"]["total"]["p95"]:.3f} 像素。',
        f'两块头部纸靶各自内部重投影 P95 为 {target[0]["error_px"]["p95"]:.3f}、{target[1]["error_px"]["p95"]:.3f} 像素。独立地面线的法向均方根为 {rms:.3f} 像素。',
    ]
    with (root/'读取说明.md').open('x',encoding='utf-8') as f:f.write('\n'.join(rows)+'\n')
    mark('完成')
    print('complete',len(points),len(mapping),text_metrics,'控制线',rms,'基线',measured)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('calibration',type=Path)
    opt=parser.parse_args()
    export(opt.calibration.resolve())
