"""在固定相机上分别检验静态背景和同期整帧的 COLMAP 几何。"""
import json,sys,itertools
from pathlib import Path
import numpy as np
import cv2
import pycolmap as pc
cv2.setNumThreads(2)
ROOT=Path(__file__).resolve().parents[2]
LAB=ROOT/'flightlab'
CAMS=sorted((ROOT/'input').glob('BC-*'))
def detect(photos,out,mode,factor,maximum=4096):
    db=out/'work.db'
    if db.exists():
        raise FileExistsError(db)
    read=pc.ImageReaderOptions()
    read.default_focal_length_factor=factor
    extract=pc.FeatureExtractionOptions()
    extract.num_threads=4
    extract.max_image_size=maximum
    extract.sift.peak_threshold=0.003
    extract.sift.max_num_features=16000
    match=pc.FeatureMatchingOptions()
    match.num_threads=4
    match.sift.max_ratio=0.8
    verify=pc.TwoViewGeometryOptions()
    verify.ransac.max_error=2.0
    pc.extract_features(db,photos,camera_mode=mode,reader_options=read,extraction_options=extract,device=pc.Device.cpu)
    pc.match_exhaustive(db,matching_options=match,verification_options=verify,device=pc.Device.cpu)
    with pc.Database.open(db) as data:
        ims=sorted(data.read_all_images(),key=lambda im:im.name)
        print('features',[(im.name,len(data.read_keypoints(im.image_id))) for im in ims])
        for a,b in itertools.combinations(ims,2):
            geo=data.read_two_view_geometry(a.image_id,b.image_id)
            print(a.name,b.name,len(geo.inlier_matches),geo.config)
    return db
def map_db(db,photos,out,minsize):
    opt=pc.IncrementalPipelineOptions()
    opt.random_seed=7
    opt.num_threads=4
    opt.min_model_size=minsize
    opt.mapper.init_min_num_inliers=40
    opt.mapper.init_min_tri_angle=5
    opt.mapper.abs_pose_min_num_inliers=20
    opt.ba_refine_principal_point=False
    (out/'sparse').mkdir()
    models=pc.incremental_mapping(db,photos,out/'sparse',options=opt)
    stats=[]
    for sid,model in models.items():
        model.write_text(out/'sparse'/str(sid))
        stats.append(dict(id=sid,views=model.num_reg_images(),points=model.num_points3D(),error=model.compute_mean_reprojection_error()))
    print('models',stats)
    (out/'models.json').write_text(json.dumps(stats))
def main(name):
    out=LAB/'work'/name
    out.mkdir()
    photos=out/'images'
    photos.mkdir()
    if name=='board':
        files=sorted((ROOT/'单点跟踪').glob('Pic_*.bmp'))
        for i in np.linspace(0,len(files)-1,7,dtype=int):
            (photos/files[i].name).symlink_to(files[i])
        db=detect(photos,out,pc.CameraMode.SINGLE,1.2)
    else:
        for cam in CAMS:
            # 全部相机使用相同的时间采样，避免把不同时间的运动特征配对。
            if name=='scene':
                stack=np.stack([cv2.imread(str(cam/f'frame_{i:06d}.bmp'),0) for i in np.linspace(135,870,15,dtype=int)])
                bg=np.partition(stack,7,axis=0)[7]
            else:
                bg=cv2.imread(str(cam/f'frame_{int(name):06d}.bmp'),0)
            if not cv2.imwrite(str(photos/(cam.name+'.png')),bg):raise IOError(cam)
        db=detect(photos,out,pc.CameraMode.PER_IMAGE,0.85)
    map_db(db,photos,out,3)
if __name__=='__main__':
    main(sys.argv[1])
