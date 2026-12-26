"""三标记原图测量所需的光度函数。"""
import cv2
import numpy as np
D=np.linspace(0,2*np.pi,192,endpoint=False)
U=np.column_stack([np.cos(D),np.sin(D)])
R=np.arange(22.,65.,.5)
RAYS=(U[:,None]*R[:,None]).astype('f')
G=np.arange(-16.,17.)
def saddle(im,center):
    # 高斯平滑图像的一阶导数在角点为零，二阶导数的特征值异号。
    x,y=np.rint(center).astype(int)
    raw=im[y-16:y+17,x-16:x+17].astype(float)
    pos=center-[x,y]
    for itr in range(15):
        a=G-pos[0];b=G-pos[1]
        s=3.5**2
        q=np.exp(-.5*a*a/s);r=np.exp(-.5*b*b/s)
        z=raw*r[:,None]*q
        ax=z.sum(0);by=z.sum(1)
        cross=b@z@a/s
        H=np.array([[((a*a/s)-1)@ax,cross],[cross,((b*b/s)-1)@by]])
        if np.linalg.det(H)>=0:raise ArithmeticError('不是鞍点')
        step=np.linalg.solve(H,np.array([a@ax,b@by]))
        pos-=step
        if np.linalg.norm(pos)>5:raise ArithmeticError('角点不在目标区域内')
        if np.linalg.norm(step)<1.e-6:return pos+[x,y]
    raise ArithmeticError('鞍点未收敛')
def ring(im,center):
    # 分开测量黑环两条边，不把图案纸的边缘作为圆周。
    x,y=np.rint(center).astype(int)
    patch=im[y-68:y+69,x-68:x+69].astype('f')
    values=cv2.remap(patch,RAYS+np.asarray(center-[x,y]+68,dtype='f'),None,cv2.INTER_CUBIC)
    white0,black,white1=(values[:,mask].mean(1) for mask in (R<26,(R>=39)&(R<48),R>=61))
    if min((white0-black).min(),(white1-black).min())<45:raise ArithmeticError('内外平台灰度不足')
    es=[]
    for a,white,sgn,interval in [(0,white0,-1,R<41),(1,white1,1,R>=43)]:
        z=(values[:,interval]-(white+black)[:,None]/2)*sgn
        pos=(z[:,:-1]<=0)&(z[:,1:]>0)
        if not np.all(pos.sum(1)==1):raise ArithmeticError('圆环径向交点不唯一')
        i,j=np.where(pos)
        rc=R[interval][j]-.5*z[i,j]/(z[i,j+1]-z[i,j])
        pts=(U*rc[:,None]).astype('f')
        ctr,diam,theta=cv2.fitEllipseDirect(pts)
        if not np.isfinite(ctr).all():raise ArithmeticError('拟合退化')
        es.append(np.array(ctr)+center)
    diff=np.linalg.norm(es[0]-es[1])
    if diff>1:raise ArithmeticError('内圆与外圆不同心')
    return np.mean(es,0),diff
def speckle(im,center,ref):
    # 反向合成仿射配准。零均值、单位范数归一化后，把亮度增益与平移对亮度的影响分开。
    middle=np.rint(center).astype(int)
    x,y=middle
    patch=im[y-51:y+52,x-51:x+52].astype(float)
    from scipy.ndimage import map_coordinates,spline_filter
    coeff=spline_filter(patch,order=3)
    target,ps,inv=ref
    M=np.eye(3)
    M[:2,2]=center-middle
    for it in range(30):
        dst=M[:2]@ps
        if abs(dst).max()>48:raise ArithmeticError('散斑超出采样区域')
        gray=map_coordinates(coeff,dst[::-1]+51,order=3,prefilter=False)
        gray-=gray.mean()
        gray/=np.linalg.norm(gray)
        delta=inv@(gray-target)
        W=np.eye(3)
        W[:2]+=delta.reshape(2,3)
        if np.max(abs(delta.reshape(2,3)@ps))<1.e-4:
            r=float(target@gray)
            if r<.95 or not np.isfinite(M).all():raise ArithmeticError(f'散斑归一化相关不足 {r}')
            return middle+M[:2,2],r
        M=M@np.linalg.inv(W)
    raise ArithmeticError('仿射配准不收敛')
def template(ref):
    img=ref.astype(float)
    yy,xx=np.mgrid[-40:41,-40:41]
    ps=np.array([xx.ravel(),yy.ravel(),np.ones(xx.size)])
    f=img[1:-1,1:-1].ravel().copy()
    f-=f.mean()
    length=np.linalg.norm(f)
    f/=length
    dy,dx=(q[1:-1,1:-1].ravel() for q in np.gradient(img))
    J=np.concatenate([ps*dx,ps*dy]).T
    J-=J.mean(0)
    J-=np.outer(f,f@J)
    return f,ps,np.linalg.pinv(J/length)
