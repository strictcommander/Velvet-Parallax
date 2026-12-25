"""固定机面对运动平面。只用靶面内的特征尝试 COLMAP，并量化两视图能否区分平面单应性。"""
from board import *
from recording import *
import pycolmap as pc
from collections import Counter
def probe(log,source):
    folder=log.art
    photos=folder/'images'
    masks=folder/'masks'
    photos.mkdir()
    masks.mkdir()
    db=folder/'target.db'
    loc=np.load(source/'tracks.npz')
    files=sorted(BOARD.glob('Pic_*.bmp'))
    x=loc['online'][:,0,0]
    # 以角点横坐标等距抽样，覆盖实际平移范围。保留整幅内参，不裁剪或缩放。
    idx=sorted({int(np.argmin(abs(x-a))) for a in np.linspace(x.min(),x.max(),17)}|{0,len(x)-1})
    assert loc['online_visible'].all()
    for i in idx:
        file=files[i]
        assert loc['frame'][i]==int(file.stem.split('-')[-1])
        (photos/file.name).symlink_to(file)
        mask=np.zeros((1080,1440),np.uint8)
        for k,(u,v) in enumerate(np.rint(loc['online'][i]).astype(int)):
            mask[v-72:v+73,u-72:u+73]=255
        if not cv2.imwrite(str(masks/(file.name+'.png')),mask):raise IOError('无法保存掩膜')
    save(folder/'selected.json',dict(frames=loc['frame'][idx].tolist(),first_query=loc['initial'].tolist(),
        basis='已知固定机位，按照目标的实际横向位移等距抽图；仅保留图案处的特征点。',camera_model='SIMPLE_RADIAL'))
    with log.stage('features'):
        reader=pc.ImageReaderOptions()
        reader.mask_path=str(masks)
        opt=pc.FeatureExtractionOptions()
        opt.sift.peak_threshold=.003
        opt.sift.first_octave=-1
        opt.num_threads=4
        pc.extract_features(db,photos,camera_mode=pc.CameraMode.SINGLE,reader_options=reader,extraction_options=opt,device=pc.Device.cpu)
    with log.stage('matching'):
        opt=pc.FeatureMatchingOptions()
        opt.num_threads=4
        opt.sift.max_ratio=.8
        test=pc.TwoViewGeometryOptions()
        test.ransac.max_error=1.5
        test.ransac.random_seed=7
        pc.match_exhaustive(db,matching_options=opt,verification_options=test,device=pc.Device.cpu)
    with log.stage('geometry'):
        rows=[];feats=[];kind=Counter()
        with pc.Database.open(db) as data:
            ims=sorted(data.read_all_images(),key=lambda im:im.name)
            assert len(ims)==len(idx)
            assert len(data.read_all_cameras())==1
            pts={}
            for im in ims:
                key=im.image_id
                pts[key]=data.read_keypoints(key)[:,:2]
                feats.append(len(pts[key]))
                m=cv2.imread(str(masks/(im.name+'.png')),0)
                u,v=np.floor(pts[key]).astype(int).T
                if not np.all(m[v,u]):raise RuntimeError('发现背景特征')
            for a,b in itertools.combinations(ims,2):
                g=data.read_two_view_geometry(a.image_id,b.image_id)
                ab=g.inlier_matches
                kind[str(g.config)]+=1
                count=0;median=None;p95=None
                if len(ab)>=4:
                    u=pts[a.image_id][ab[:,0]]
                    v=pts[b.image_id][ab[:,1]]
                    H,good=cv2.findHomography(u,v,cv2.USAC_MAGSAC,1.5)
                    if H is not None:
                        err=np.linalg.norm(cv2.perspectiveTransform(u[:,None],H)[:,0]-v,axis=1)
                        count=int((err<=1.5).sum())
                        median,p95=np.percentile(err,[50,95])
                rows.append([a.name,b.name,str(g.config),len(ab),count,median,p95])
        table(folder/'双视图匹配.csv','图像一,图像二,COLMAP几何类型,通过匹配数,单应性解释数,单应性偏差中位_px,单应性偏差P95_px'.split(','),rows)
        print(kind,feats)
    with log.stage('mapping'):
        sparse=folder/'sparse'
        sparse.mkdir()
        opts=pc.IncrementalPipelineOptions()
        opts.min_model_size=3
        opts.num_threads=4
        opts.random_seed=7
        opts.mapper.init_min_num_inliers=40
        opts.mapper.init_min_tri_angle=5
        opts.mapper.abs_pose_min_num_inliers=20
        models=pc.incremental_mapping(db,photos,sparse,options=opts)
        specs=[]
        for key,model in models.items():
            model.write_text(sparse/str(key))
            camera,=model.cameras.values()
            specs.append(dict(index=int(key),views=model.num_reg_images(),points=model.num_points3D(),intrinsics=camera.params.tolist(),fit_px=model.compute_mean_reprojection_error()))
        matches=sum(r[3] for r in rows)
        hom=sum(r[4] for r in rows)
        obs=json.loads((LAB/'work/target/observability.json').read_text())
        log.update(completed_images=len(ims),expected_images=len(ims))
        summary=dict(input_count=len(files),selected=len(idx),feature_count=feats,types=dict(kind),verified_matches=matches,
                          homography_inliers_1_5px=hom,explained=hom/matches if matches else None,models=specs,calibration=obs,
                          interpretation='模型中的不同图像是靶面相对于相机的位置。单机缺少已知焦距和独立尺度，三维结果不能作为真实世界深度。')
        save(folder/'observability.json',summary)
    print(summary)
if __name__=='__main__':
    with Session('calibration','单相机图案掩膜COLMAP',19,'frame_000414-frame_002432') as log:
        probe(log,Path(sys.argv[1]))
