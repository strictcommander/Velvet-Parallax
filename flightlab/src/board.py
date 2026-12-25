"""单相机三靶标。区分直接像素轨迹、靶面投影坐标和可观测的深度。"""
from tracks import *
import cv2,sys
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
cv2.setNumThreads(1)
BOARD=ROOT/'单点跟踪'
POINTS=np.array([[-1,-1],[0,-1],[-1,0],[0,0],[1,0],[0,1],[1,1]],float)
def inputs():
    files=sorted(BOARD.glob('Pic_*.bmp'))
    frame=np.array([int(p.stem.split('-')[-1]) for p in files])
    dates=[datetime.strptime(p.stem[4:21],'%Y%m%d%H%M%S%f') for p in files]
    t=np.array([(d-dates[0]).total_seconds() for d in dates])
    assert len(frame)==2019 and np.all(np.diff(frame)==1) and np.all(np.diff(t)>0)
    a=loadmat(one('单点跟踪/三点跟踪结果*/tracking.mat'))
    assert np.array_equal(frame,a['frame'].ravel()) and np.allclose(t,a['time_s'].ravel())
    return files,frame,t,a['image_xy_zero'],a['ref_xy_zero']
def locate(item):
    path,ctr,D=item
    im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if im.shape!=(1080,1440):raise ValueError(path)
    # 神经跟踪给出搜索初值，由原图的局部梯度矩阵确定七个角点。
    init=np.ascontiguousarray(ctr+D,dtype=np.float32)
    xy=cv2.cornerSubPix(im,init.copy(),(7,7),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,.0001))
    if np.linalg.norm(xy-init,axis=1).max()>6:raise ValueError(f'{path} 阵列初始角点偏离')
    return xy
def dehom(x):
    return x[...,:2]/x[...,2:]
def camera_constraint(H):
    # 零斜切、主点固定在图像中心，利用旋转列垂直与等长两条方程求 1/f²。
    C=np.array([[1,0,-719.5],[0,1,-539.5],[0,0,1.]])
    A=C@H
    a,b=A[:,:,0],A[:,:,1]
    f=np.stack([a*b,a*a-b*b],axis=1)
    lhs=f[:,:,:2].sum(2)
    rhs=-f[:,:,2]
    q=(lhs*rhs).sum(1)/(lhs*lhs).sum(1)
    good=q>0
    print('positive focal squared',int(good.sum()),len(q),'focal percentiles',np.percentile(1/np.sqrt(q[good]),[5,50,95]) if good.any() else 'none')
    v=np.stack([a[:,0]*b[:,0],a[:,0]*b[:,1]+b[:,0]*a[:,1],a[:,1]*b[:,1],a[:,2]*b[:,0]+a[:,0]*b[:,2],a[:,2]*b[:,1]+a[:,1]*b[:,2],a[:,2]*b[:,2]],1)
    def quad(a):
        x,y,z=a.T
        return np.stack([x*x,2*x*y,y*y,2*x*z,2*y*z,z*z],1)
    V=np.vstack([v,quad(a)-quad(b)])
    # 按画幅归一化后检验正定性。纯平移不能提供多方向的旋转约束。
    scale=np.array([1,1,1,1440,1440,1440**2])
    u,s,w=np.linalg.svd(V*scale,full_matrices=False)
    aa,ab,bb,ac,bc,cc=w[-1]
    B=np.array([[aa,ab,ac],[ab,bb,bc],[ac,bc,cc]])/cc
    print('singular',s,'eigenvalues',np.linalg.eigvalsh(B))
    return dict(f2_positive=int(good.sum()),n=len(q),eigenvalues=np.linalg.eigvalsh(B).tolist(),singular=s.tolist())
def prepare(folder):
    files,frame,t,pos,ref=inputs()
    co=np.load(one('单点跟踪/预训练对比_*/CoTracker3.npz'))
    assert np.array_equal(co['frame'],frame) and co['visible'].all()
    folder.mkdir()
    # 根据第一帧可见方格尺寸进行初始化，后续角点完全由当前图像拟合。
    D=POINTS@np.array([[52.5,1.],[-1.,53.]])
    with ThreadPoolExecutor(4) as pool:
        xy=np.array(list(pool.map(locate,zip(files,co['xy'][:,0],itertools.repeat(D)))))
    H=np.array([cv2.findHomography(POINTS,x,0)[0] for x in xy])
    pred=dehom(np.column_stack([POINTS,np.ones(len(POINTS))])@H.transpose(0,2,1))
    err=np.linalg.norm(xy-pred,axis=-1)
    print('grid reprojection',np.percentile(err,[50,95,100]))
    result=camera_constraint(H)
    np.savez(folder/'corners.npz',xy=xy,H=H,frame=frame,t=t,pos=pos,ref=ref,err=err)
    (folder/'observability.json').write_text(json.dumps(result,indent=2))
def audit(folder):
    raw=np.load(folder/'corners.npz')
    xy,H,frame,t,pos,ref,err=[raw[k] for k in ('xy','H','frame','t','pos','ref','err')]
    uv1=np.concatenate([pos,np.ones((*pos.shape[:2],1))],-1)
    local=dehom(uv1@np.linalg.inv(H).transpose(0,2,1))
    print('local range',np.ptp(local,0),'local mean',local.mean(0))
    # 比较三点运动，检验同一靶面是否可由单一图像位移描述。
    disp=pos-pos[:1]
    print('differential displacement',np.percentile(np.linalg.norm(disp-disp[:,:1],axis=2),[50,95,100],axis=0))
    print('change of scale',np.percentile(np.linalg.norm(xy[:,0]-xy[:,6],axis=1),[0,5,50,95,100]))
    print('depth data',len(frame),'duration',t[-1])
if __name__=='__main__':
    out=LAB/'work'/'target'
    if 'prepare' in sys.argv:prepare(out)
    audit(out)
