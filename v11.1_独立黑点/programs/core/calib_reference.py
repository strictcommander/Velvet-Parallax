"""仅适用于已单独确认机位和内参未变的原始标定，输出指定相机坐标，不作基座或机体定向。"""
from pathlib import Path
import argparse
import numpy as np
from calib_scene import CAMS,external,save,session,centers
from calib_optics import camera_frame

def solve(source,reference,out):
    T,P=external(source)
    camera_frame(T,P)
    j=CAMS.index(reference)
    C=centers(T)
    i,k=np.triu_indices(len(C),1)
    baselines=np.linalg.norm(C[i]-C[k],axis=1)
    if np.any(baselines<=0):raise ValueError('相机光心重合，无法建立独立视角')
    A=np.eye(4)
    A[:3,:3]=T[j,:,:3].T
    A[:3,3]=C[j]
    t=T@A
    camera_frame(t,P)
    np.testing.assert_allclose(t[j],np.eye(3,4),rtol=0,atol=1.e-9)
    np.testing.assert_allclose(centers(t),(C-C[j])@T[j,:,:3].T,rtol=0,atol=1.e-9)
    np.savez(out/'cameras.npz',T=t,P=P,cameras=np.array(CAMS),coordinate_system='reference_camera',
             reference_camera=reference,external_from_reference=A)
    meta=dict(camera_source=str(source.resolve(strict=True)),cameras=list(CAMS),reference_camera=reference,
              coordinate_system='以指定相机光心为原点，X向图像右方，Y向图像下方，Z沿视轴朝前。未建立基座、重力或机体坐标。',
              scale='米制尺度和机位有效性依赖独立标定的实测条件。此入口不验证当前相机是否被移动。',
              pairs=[[CAMS[a],CAMS[b],float(d)] for a,b,d in zip(i,k,baselines)])
    save(out/'原始机位说明.json',meta)
    print(meta,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--camera-source',type=Path,required=True)
    cli.add_argument('--reference-camera',choices=CAMS,required=True)
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    with session('原始机位参考系',args.output) as out:solve(args.camera_source,args.reference_camera,out)
