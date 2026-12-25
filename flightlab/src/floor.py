"""以地面方框中心为原点，平面法向朝上，四台相机用于地面重投影核验。"""
from geometry import *
import sys
# 在背景合成图上指认地面胶带的内框。顺序是图像左上、右上、右下、左下。
# 只用内框边界搜索带，不直接以人工读数作为测量值。
GUESSES=[
[[136,71],[344,84],[342,228],[88,217]],
[[281,94],[480,57],[564,191],[322,248]]]
def unit(v):
    return v/np.linalg.norm(v)
def edge(im,pt1,pt2):
    # 沿内法向从暗胶带进入亮地板，最小化边缘点到直线的正交距离。
    d=unit(pt2-pt1)
    n=np.array([-d[1],d[0]])
    along=np.linspace(.10,.90,400)
    ts=np.linspace(-18.,18.,37)
    center=pt1+(pt2-pt1)*along[:,None]
    p=center[:,None]+ts[:,None]*n
    z=cv2.remap(im,p.astype('f'),None,cv2.INTER_LINEAR).astype(float)
    h=cv2.GaussianBlur(z,(7,11),1.2,sigmaY=2.5)
    g=np.gradient(h,axis=1)
    idx=np.arange(len(g))
    j=g.argmax(1)
    keep=(j>0)&(j<len(ts)-1)&(g[idx,j]>.65)
    if keep.sum()<40:raise RuntimeError('地面边界对比不足')
    measured=center[keep]+ts[j[keep],None]*n
    # 标准稳健正交回归，直线交点位于非采样区。
    line=cv2.fitLine(measured.astype('f'),cv2.DIST_WELSCH,0,.01,.00001).ravel()
    a,b=-line[1],line[0]
    e=np.array([a,b,-a*line[2]-b*line[3]])
    print('edge',len(measured),float(np.median(abs(measured@e[:2]+e[2]))))
    return e
def corners(im,guess):
    points=(np.array(guess)+.5)/.3-.5+[850,2050]
    lines=[edge(im,a,b) for a,b in zip(points,np.roll(points,-1,axis=0))]
    z=np.cross(np.roll(lines,1,axis=0),lines)
    return z[:,:2]/z[:,2:]
def align(T,P):
    xy=np.full((4,4,2),np.nan)
    for i in (2,3):
        im=cv2.imread(str(LAB/'work/scene/images'/(CAMS[i]+'.png')),0)
        xy[:,i]=corners(im,GUESSES[i-2])
    plane,err=triangulate(xy,T,P)
    print('二维角点',xy[:,2:].round(2),'重投影',err[:,2:].round(2))
    mean=plane.mean(0)
    a,b,c,d=plane
    print('边长',np.linalg.norm(plane-np.roll(plane,1,axis=0),axis=1))
    _,singular,V=np.linalg.svd(plane-mean)
    up=V[2]
    if up@(centers(T).mean(0)-mean)<0:up=-up
    print('共面偏差',((plane-mean)@up).round(5))
    print('投影检验',((project(plane,T,P)[0][:,:2]-[850.,2050.])*.3).round(1))
    x=unit((b-a+c-d)-up*(up@(b-a+c-d)))
    Q=np.array([x,np.cross(up,x),up])
    R=T[:,:,:3]@Q.T
    trans=T[:,:,3]+T[:,:,:3]@mean
    new=np.concatenate([R,trans[:,:,None]],axis=2)
    print('地面坐标',((plane-mean)@Q.T).round(4),'相机中心',centers(new).round(4))
    return new,xy,(plane-mean)@Q.T
if __name__=='__main__':
    data=Path(sys.argv[1])
    if data.is_dir():
        T,P=cams(data)
        T,_=world(T,read_prior())
    else:
        obj=np.load(data)
        T,P=obj['T'],obj['P']
    T,uv,X=align(T,P)
    if len(sys.argv)>2:
        with Path(sys.argv[2]).open('xb') as f:np.savez(f,T=T,P=P,corners=uv,ground=X)
