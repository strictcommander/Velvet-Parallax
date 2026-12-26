"""以固定基座孔和独立标定格校正当前视轴。需要同场独立标定得到的光心和内参，不读飞机标记。"""
from pathlib import Path
import argparse,json
import cv2
import numpy as np
from point_rank import point_rank
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from calib_scene import CAMS,ROOT,FRAMES,VAL,session,external,save,points,centers,write_table
from calib_optics import distortion,project,triangulate,extrinsics,camera_frame
from calib_match import stats
from calib_ties import assemble

# 场地局部搜索起点在开发时段的静态影像上单独标注，均为原图零基像素。
# 同名才表示同一物点。两块朝向不同的格纸虽然图案相同，必须分别编号。
# --landmarks 文件以 cameras 映射机位和物点及像素，reoriented 列出转动过的机位。孔表示圆孔，格表示角点。

def load_scene(scene,landmarks):
    scene=Path(scene).resolve(strict=True)
    if not scene.is_relative_to(ROOT/'flightlab'):raise ValueError('需要本次独立生成的静态场景')
    meta=json.loads((scene/'configuration.json').read_text(encoding='utf-8'))
    ok=json.loads((scene/'pipeline_complete.json').read_text(encoding='utf-8'))
    with (scene/'阶段日志.jsonl').open(encoding='utf-8') as fp:start=json.loads(fp.readline())
    used=meta['subset_A']+meta['subset_B']
    if ok['stage']!='complete' or start['cameras']!=list(CAMS) or len(set(used))!=len(used) or not np.isin(used,FRAMES[~VAL]).all():
        raise ValueError('场景机位、时段或生成状态不符')
    spec=Path(landmarks).resolve(strict=True)
    if not spec.is_relative_to(ROOT):raise ValueError('场地配置必须位于项目目录内')
    cfg=json.loads(spec.read_text(encoding='utf-8-sig'))
    cams=cfg['cameras']
    if not set(CAMS).issubset(cams):raise ValueError('请用 --landmarks 提供当前每一机位的固定点物理编号及量测初值')
    if not set(cfg['reoriented']).issubset(cams):raise ValueError('转向相机未在地标表中定义')
    names=sorted(set().union(*(cams[cam].keys() for cam in CAMS)))
    init=np.full((len(names),len(CAMS),2),np.nan)
    for j,cam in enumerate(CAMS):
        for k,v in cams[cam].items():
            if not k.startswith(('孔','格')) or np.shape(v)!=(2,) or not np.isfinite(v).all() or np.any(np.array(v)<16) or np.any(np.array(v)>=[4080,2984]):
                raise ValueError((cam,k,v))
            init[names.index(k),j]=v
    if np.any(np.isfinite(init[...,0]).sum(1)<2):
        raise ValueError('固定点编号存在单机观测，需提供多机同名物点')
    return names,init,cfg

def hole(im,uv):
    # 在独立孔位局部拟合倾斜亮度面和负极性椭圆高斯，中心是两个待估平移量。
    x0,y0=np.rint(uv).astype(int)
    patch=im[y0-7:y0+8,x0-9:x0+10].astype(float)
    y,x=np.indices(patch.shape,dtype=float)-np.array([7,9])[:,None,None]
    def f(u):
        px,py,sx,sy,k,u0,ux,uy,contrast=u
        dx=(x-px)/sx;dy=(y-py-k*(x-px))/sy
        z=np.exp(-.5*(dx*dx+dy*dy))
        return (u0+ux*x+uy*y+contrast*z-patch).ravel()
    s=least_squares(f,[0.,0.,4.,2.5,0.,np.mean(patch),0.,0.,-np.ptp(patch)],
        bounds=([-4,-4,1.,1.,-1.,0,-20,-20,-255],[4,4,6.,5.,1.,255,20,20,0]))
    if not s.success or np.any(s.active_mask) or np.linalg.matrix_rank(s.jac)<len(s.x):
        raise ArithmeticError(('基座孔未可靠定位',uv))
    return np.array([x0,y0])+s.x[:2]

def locate(scene,names,init,side):
    out=init.copy()
    for c,cam in enumerate(CAMS):
        im=cv2.imread(str(scene/f'{cam}_{side}.png'),0)
        if im is None or im.shape!=(3000,4096):raise IOError(cam)
        for i in np.flatnonzero(np.isfinite(init[:,c,0])):
            v=init[i,c]
            if names[i].startswith('孔'):out[i,c]=hole(im,v)
            else:
                xy=np.array([v],dtype=np.float32)
                corner=cv2.cornerSubPix(im,xy,(5,5),(-1,-1),(3,80,1.e-5))[0]
                if np.any(abs(corner-v)>5):raise ArithmeticError(('格点超出局部搜索区',cam,names[i]))
                out[i,c]=corner
        obs=out[np.isfinite(out[:,c,0]),c]
        if len(np.unique(obs,axis=0))!=len(obs):raise ArithmeticError('重复匹配到同一固定点')
    return out

def initialise(T,P,x,turned):
    # 首先仅用方向未大变的机位交会。以共同固定点的两组单位向量求旋转初值。
    C=centers(T)
    R=T[:,:,:3].copy()
    y=x.copy();y[:,turned]=np.nan
    X,_=triangulate(y,T,P)
    for j in np.flatnonzero(turned):
        idx=np.isfinite(X[:,0])&np.isfinite(x[:,j,0])
        if idx.sum()<3:raise ValueError(('独立参考机位交会可见的固定点不足三个',CAMS[j]))
        source=X[idx]-C[j]
        target=np.column_stack((points(x[idx,j],P[j]),np.ones(idx.sum())))
        normalized=lambda z:z/np.linalg.norm(z,axis=1,keepdims=True)
        R[j]=Rotation.align_vectors(normalized(target),normalized(source))[0].as_matrix()
    return extrinsics(R,C)

def orient(T,P,x):
    # 光心取外部勘测值，未知量为每台相机转角及非共线地标三维位置。
    C=centers(T)
    if point_rank(C)<2:raise ValueError('纯光心转角校正至少需三个不共线的光心')
    i,c=np.nonzero(np.isfinite(x[...,0]))
    X,_=triangulate(x,T,P)
    n=3*len(C)
    if not np.isfinite(X).all() or 2*len(i)<n+X.size:raise ValueError('多机约束不足或三角点不可测')
    def decode(u):
        return Rotation.from_rotvec(u[:n].reshape(-1,3)).as_matrix()@T[:,:,:3],X+u[n:].reshape(-1,3)
    def residual(u):
        R,Y=decode(u)
        V=(R[c]@(Y[i]-C[c])[...,None])[...,0]
        return (distortion(V,P[c])-x[i,c]).ravel()
    sol=least_squares(residual,np.zeros(n+X.size),method='lm',max_nfev=100,x_scale='jac')
    if not sol.success or np.linalg.matrix_rank(sol.jac)!=len(sol.x):raise ArithmeticError('固定点约束不足或转角求解未收敛')
    R,Y=decode(sol.x)
    t=extrinsics(R,C)
    if np.any(project(Y,t,P)[1][i,c]<=0):raise ArithmeticError('固定点位于相机后方')
    return t

def world(X,names,T):
    # 地面基准为四个螺孔的中心面。X 轴沿孔0→孔1及孔3→孔2平均，Z 轴朝向相机侧，Y 按右手系。
    a,b,c,d=[X[names.index('孔'+str(j))] for j in range(4)]
    corners=np.array([a,b,c,d])
    origin=corners.mean(0)
    _,s,v=np.linalg.svd(corners-origin)
    if s[1]<np.finfo(float).eps*s[0]*4:raise ArithmeticError('基准点共线')
    z=v[2]
    if (centers(T).mean(0)-origin)@z<0:z=-z
    y=np.cross(z,b-a+c-d)
    y/=np.linalg.norm(y)
    R=np.stack((np.cross(y,z),y,z))
    A=np.eye(4)
    A[:3,:3]=R.T;A[:3,3]=origin
    return T@A,A

def comparable(e):
    return stats(e[np.isfinite(e)])

def solve(scene,camera_source,out,landmarks):
    names,init,cfg=load_scene(scene,landmarks)
    T,P=external(camera_source)
    camera_frame(T,P)
    if not set(['孔0','孔1','孔2','孔3']).issubset(names):raise ValueError('本地基准需要顺序标明共同基座的四个螺孔')
    turned=np.isin(CAMS,cfg['reoriented'])
    x=locate(scene,names,init,'A')
    b=locate(scene,names,init,'B')
    coarse=initialise(T,P,x,turned)
    t=orient(coarse,P,x)
    camera_frame(t,P)
    X,e=triangulate(x,t,P)
    check=project(X,t,P)[0]
    err=np.linalg.norm(check-b,axis=-1)
    if not np.array_equal(np.isfinite(e),np.isfinite(x[...,0])):raise ArithmeticError('观测数量不符')
    tb,A=world(X,names,t)
    camera_frame(tb,P)
    local=(X-A[:3,3])@A[:3,:3]
    np.testing.assert_allclose(project(local,tb,P)[0],check,rtol=0,atol=1.e-8)
    # 交叉核验按实体划分，整列角点在标定前完全拿掉，再用该点本身的双机或多机像素做独立交会。
    fold=np.empty(len(names),int)
    for j,tag in enumerate(names):
        group=[k for k,z in enumerate(names) if z[0]==tag[0]]
        fold[j]=group.index(j)%4
    cv=np.full_like(err,np.nan)
    for j in range(4):
        use=fold!=j
        warm=initialise(T,P,x[use],turned)
        p=orient(warm,P,x[use])
        cv[~use]=triangulate(b[~use],p,P)[1]
    if not np.array_equal(np.isfinite(cv),np.isfinite(e)):raise ArithmeticError('留出标定点数量不符')
    np.savez(out/'cameras.npz',T=t,P=P,cameras=np.array(CAMS),T_base=tb,external_from_base=A,
        coordinate_system='external_survey',T_initial=T,T_coarse=coarse,anchors=np.array(names),xyz=X,xyz_base=local,obs_A=x,obs_B=b)
    save(out/'configuration.json',dict(scene=str(scene.resolve()),camera_source=str(camera_source.resolve()),landmark_source=str(landmarks.resolve()),landmarks=cfg))
    rows=[]
    for j,c in np.argwhere(np.isfinite(x[...,0])):
        rows.append([names[j],CAMS[c],*init[j,c],*x[j,c],*b[j,c],*X[j],*local[j],e[j,c],err[j,c],fold[j],cv[j,c]])
    write_table(out/'固定场景标定.csv','编号,相机,种子x,种子y,Ax,Ay,Bx,By,外部X_m,外部Y_m,外部Z_m,基座X_m,基座Y_m,基座Z_m,A拟合_px,B复测_px,折号,整点留出B交会_px',rows)
    summary=dict(cameras=list(CAMS),landmarks=len(names),orientation_change_deg=np.degrees(Rotation.from_matrix(t[:,:,:3]@T[:,:,:3].transpose(0,2,1)).magnitude()).tolist(),
        A_fit=comparable(e),B_repeat=comparable(err),B_held_landmark=comparable(cv),
        base_heights_mm=[float(1000*local[names.index('孔'+str(j)),2]) for j in range(4)],
        coordinate_system='T 对应外部标定坐标，T_base 对应四孔中心的基座局部系。米制尺度与光心固定假设依赖独立实测基线。',
        colmap=assemble(out,t,P,X[None],x[None],np.array([-1])))
    save(out/'固定场景标定.json',summary)
    print(summary,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scene',type=Path)
    cli.add_argument('--camera-source',type=Path,required=True)
    cli.add_argument('--landmarks',type=Path,required=True)
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    with session('固定场景标定',args.output) as out:solve(args.scene,args.camera_source,out,args.landmarks)
