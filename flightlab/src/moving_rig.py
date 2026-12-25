"""将同步多视角的独立时刻视为不同空间点，在固定外参下联合标定。"""
from tracks import *
import pycolmap as pc
import sys
def build(out,x,prior,train):
    out.mkdir()
    photos=out/'photos'
    photos.mkdir()
    for k in CAMS:
        (photos/(k+'.bmp')).symlink_to(files(k,FIRST))
    db=out/'sfm.db'
    with pc.Database.open(db):
        pass
    pc.import_images(db,photos,pc.CameraMode.PER_IMAGE)
    with pc.Database.open(db) as d:
        images=sorted(d.read_all_images(),key=lambda im:im.name)
        idx=[]
        for i,im in enumerate(images):
            assert im.name==CAMS[i]+'.bmp'
            cam=d.read_camera(im.camera_id)
            prev=prior[CAMS[i]]
            K=np.array(prev['K'])
            cam.params=np.array([K[0,0],K[0,2],K[1,2],prev['distortion_opencv'][0]])
            cam.has_prior_focal_length=True
            d.update_camera(cam)
            v=x[train,i].reshape(-1,2)
            good=np.isfinite(v).all(1)
            idx.append(np.flatnonzero(good))
            # COLMAP 像素中心从 0.5 开始。
            d.write_keypoints(im.image_id,(v[good]+0.5).astype('f'))
        pairs=[]
        for i,j in itertools.combinations(range(4),2):
            _,a,b=np.intersect1d(idx[i],idx[j],return_indices=True)
            d.write_matches(images[i].image_id,images[j].image_id,np.column_stack([a,b]).astype(np.uint32))
            pairs.append(images[i].name+' '+images[j].name)
        (out/'pairs.txt').write_text('\n'.join(pairs)+'\n')
    o=pc.TwoViewGeometryOptions()
    o.min_num_inliers=12
    o.ransac.max_error=2
    o.ransac.random_seed=17
    pc.verify_matches(db,out/'pairs.txt',o)
    with pc.Database.open(db) as d:
        for a,b in itertools.combinations(images,2):
            t=d.read_two_view_geometry(a.image_id,b.image_id)
            print('pair',a.name,b.name,len(t.inlier_matches),t.config)
def solve(out,refine):
    mp=out/('free' if refine else 'fixed')
    mp.mkdir()
    opt=pc.IncrementalPipelineOptions()
    opt.num_threads=4
    opt.min_model_size=4
    opt.min_num_matches=12
    opt.random_seed=17
    opt.mapper.init_min_num_inliers=40
    opt.mapper.init_min_tri_angle=6
    opt.mapper.abs_pose_min_num_inliers=20
    opt.mapper.abs_pose_refine_focal_length=refine
    opt.mapper.abs_pose_refine_extra_params=refine
    opt.triangulation.ignore_two_view_tracks=False
    opt.ba_refine_focal_length=refine
    opt.ba_refine_extra_params=refine
    opt.ba_refine_principal_point=False
    models=pc.incremental_mapping(out/'sfm.db',out/'photos',mp,options=opt)
    for k,m in models.items():
        print('solved',refine,k,m.num_reg_images(),m.num_points3D(),m.compute_mean_reprojection_error())
        m.write_text(mp/str(k))
        print('CAMERAS',[(im.name,im.camera.params.round(4),im.projection_center().round(4)) for im in m.images.values() if im.has_pose])
if __name__=='__main__':
    timing()
    out=LAB/'work'/sys.argv[1]
    x=legacy() if len(sys.argv)==2 else np.load(sys.argv[2])
    build(out,x,read_prior(),~validation_frames())
    for refine in (False,True):
        solve(out,refine)
