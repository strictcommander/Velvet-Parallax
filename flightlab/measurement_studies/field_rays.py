"""用多条空间射线的正交距离独立交会，不用冻结程序的三角算法或刚体位置。"""
import numpy as np

from field_io import require, pixels, distance


def normalized(uv, p):
    """对五项 Brown 变形求数值逆，检查全部点的正向残差。"""
    target=(uv-p[2:4])/p[:2]
    k1,k2,p1,p2,k3=p[4:]
    x,y=target.T.copy()
    for step in range(16):
        r=x*x+y*y
        a=1+r*(k1+r*(k2+r*k3))
        dx=x*a+p2*(r+2*x*x)+2*p1*x*y-target[:,0]
        dy=y*a+p1*(r+2*y*y)+2*p2*x*y-target[:,1]
        if np.max(np.hypot(dx,dy))<1e-13:
            return np.column_stack((x,y,np.ones_like(x)))
        dr=2*(k1+r*(2*k2+3*k3*r))
        xx=a+x*x*dr+6*p2*x+2*p1*y
        yy=a+y*y*dr+6*p1*y+2*p2*x
        xy=x*y*dr+2*p2*y+2*p1*x
        h=xx*yy-xy*xy
        if np.any(h==0):
            raise ArithmeticError("畸变逆映射奇异")
        x-=(yy*dx-xy*dy)/h
        y-=(xx*dy-xy*dx)/h
    raise ArithmeticError("畸变逆映射未收敛")


def crossing(z,eligible,indices):
    """一个观测也不删。对每个真实使用的相机组合整批求解，秩亏及负深度显式保留。"""
    seen=z["ids"]>=0
    codes=np.zeros(eligible.shape,dtype=np.uint16)
    for c in indices:
        codes+=seen[:,c,:].astype(np.uint16)*(1<<c)
    points=np.full((*eligible.shape,3),np.nan)
    status=np.full(eligible.shape,-1,dtype=np.int8)
    status[eligible]=0
    angles=np.full(eligible.shape,np.nan)
    for code in np.unique(codes[eligible]):
        views=[i for i in indices if int(code)&(1<<i)]
        if len(views)<2:
            continue
        t,k=np.where(eligible&(codes==code))
        rays=[]
        centers=[]
        for j in views:
            a=z["T"][j]
            slope=normalized(z["obs"][t,j,k],z["P"][j])
            direction=slope@a[:,:3]
            direction/=np.linalg.norm(direction,axis=1,keepdims=True)
            rays.append(direction)
            centers.append(-a[:,:3].T@a[:,3])
        d=np.stack(rays,axis=1)
        o=np.stack(centers)
        sep=np.min(abs(d@d.transpose(0,2,1)),axis=(1,2))
        angles[t,k]=np.degrees(np.arccos(np.minimum(1.,sep)))
        # [d]×(X-C)=0。每条射线单位化后直接 QR，不形成正规方程。
        cross=np.cross(d[:,:,None,:],np.eye(3))
        matrix=cross.reshape(len(t),-1,3)
        rhs=(cross@o[:,:,None]).reshape(len(t),-1,1)
        good=np.linalg.matrix_rank(matrix)==3
        status[t,k]=1
        if not good.any():
            continue
        q,r=np.linalg.qr(matrix[good])
        xyz=np.linalg.solve(r,q.swapaxes(1,2)@rhs[good])[...,0]
        t,k=t[good],k[good]
        ahead=np.all(np.sum((xyz[:,None]-o)*d[good],axis=2)>0,axis=1)
        status[t,k]=2
        points[t[ahead],k[ahead]]=xyz[ahead]
        status[t[ahead],k[ahead]]=3
    require(np.all((status==3)==np.isfinite(points).all(2)),"交会状态和坐标不一致")
    return points,status,angles


def residuals(z,xyz,slots):
    out=np.full(slots.shape,np.nan)
    for j in z["cameras"]:
        i,k=np.where(slots[:,j])
        out[i,j,k]=distance(pixels(xyz[i,k],z["T"][j],z["P"][j]),z["obs"][i,j,k])
    return out
