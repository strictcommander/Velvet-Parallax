"""固定未转向相机光心，以开发时段白孔和现场观测联合约束转向相机和镜头。"""
import numpy as np
from field_calibration import triangulate, distortion, centers


def skew(a):
    h=np.zeros((len(a),3,3),dtype=a.dtype)
    x,y,z=a.T
    h[:,0,1]=-z
    h[:,1,0]=z
    h[:,0,2]=y
    h[:,2,0]=-y
    h[:,1,2]=-x
    h[:,2,1]=x
    return h


def sum_rows(a,i,n):
    # 每个物点应有至少两机观测。不同物点向量化，同一物点仍按原观测次序从零累加。
    size=np.bincount(i,minlength=n)
    if len(size)!=n or size.min()<2 or np.any(i[1:]<i[:-1]):
        raise ValueError('标定输入组号缺失、乱序或观测不足')
    begin=np.cumsum(size)-size
    out=np.zeros((n,*a.shape[1:]))
    out+=a[begin]
    out+=a[begin+1]
    for j in range(2,int(size.max())):
        rows=np.flatnonzero(size>j)
        out[rows]+=a[begin[rows]+j]
    return out


def pixel_area(xy):
    """每个观测占用边长一像素的方形支持域，重叠部分在全部覆盖者间均分面积。"""
    if not np.isfinite(xy).all() or xy.ndim!=2 or xy.shape[1]!=2:
        raise ValueError('像素位置无效')
    n=len(xy)
    if not n:
        return np.empty(0)
    # 整体平移不影响面积。以下用 [x,x+1] 与 [y,y+1] 表示测量的原生像素范围。
    xx,yy=xy.T
    grid,at=np.unique(np.r_[xx,xx+1.],return_inverse=True)
    left,right=at[:n],at[n:]
    yvals,yi=np.unique(np.r_[yy,yy+1.],return_inverse=True)
    lower,upper=yi[:n],yi[n:]
    area=np.zeros(n)
    covered=0.
    for j,width in enumerate(np.diff(grid)):
        ids=np.flatnonzero((left<=j)&(j<right))
        if len(ids)==0:
            continue
        if len(ids)==1:
            area[ids]+=width
            covered+=width
            continue
        bot=lower[ids]
        top=upper[ids]
        cuts,reverse,count=np.unique(np.r_[bot,top],return_inverse=True,return_counts=True)
        start,end=np.split(reverse,2)
        balance=np.bincount(start,minlength=len(cuts))*2-count
        depth=np.cumsum(balance)[:-1]
        height=np.diff(yvals[cuts])
        mask=depth>0
        share=np.zeros_like(height)
        share[mask]=height[mask]/depth[mask]
        integral=np.r_[0.,np.cumsum(share)]
        area[ids]+=width*(integral[end]-integral[start])
        covered+=width*height[mask].sum()
    if not ((area>0).all() and np.all(area<=1.+1.e-10) and np.isclose(area.sum(),covered,rtol=1.e-10)):
        raise ArithmeticError('像素面积没有守恒')
    return area


class Optic:
    """外部勘测提供尺度和世界系，固定至少三个不共线的光心，局部三维点独立消元。"""
    def __init__(self,T,P,obs,turned,*,n_anchor):
        self.cols=(0,2,3,4,5,6,7)
        self.j=len(self.cols)
        C=centers(T)
        self.n=len(obs)
        self.i,self.c=np.nonzero(np.isfinite(obs[...,0]))
        self.obs=obs[self.i,self.c]
        self.area=np.empty(len(self.obs))
        for camera in range(len(P)):
            mask=self.c==camera
            self.area[mask]=pixel_area(self.obs[mask])
        # 每机各自保留亮点的总有效面积，机内所有开发观测平分。场地点保持自己的份额。
        if not 0<n_anchor<self.n:
            raise ValueError('需同时提供场地与开发观测')
        self.weight=self.area.copy()
        for camera in range(len(P)):
            mask=(self.c==camera)&(self.i>=n_anchor)
            if not np.any(mask):
                raise ValueError('相机缺少可用开发观测')
            self.weight[mask]=self.area[mask].mean()
            if not np.isclose(self.area[mask].sum(),self.weight[mask].sum(),rtol=1.e-12):
                raise ArithmeticError('亮点权重与覆盖面积不符')
        self.translation=tuple(turned)
        anchors=np.asarray([p for j,p in enumerate(C) if j not in self.translation])
        if len(anchors)<3 or np.linalg.matrix_rank(anchors-anchors.mean(0))<2:
            raise ArithmeticError('要求至少三个不共线的固定光心')
        self.nlens=3*(len(C)+len(self.translation))
        self.width=self.nlens+self.j*len(C)
        X,_=triangulate(obs,T,P)
        if not np.isfinite(X).all() or 2*len(self.obs)<3*self.n+self.width:
            raise ValueError('点集不足以同时估计相机和镜头')
        self.initial=T[:,:,:3].copy(),C,P.copy(),X

    def evaluate(self,state,derivative):
        # 残差和状态用扩展精度累计，消元用双精度；以毫米尺度约束相机时避免末步舍入影响下降判据。
        R,C,P,X=(np.asarray(row,np.longdouble) for row in state)
        c=self.c
        v=(R[c]@(X[self.i]-C[c])[...,None])[...,0]
        if np.any(v[:,2]<=0):
            raise ArithmeticError('相机后方观测')
        e=np.asarray(distortion(v,P[c])-self.obs,np.float64)
        if not derivative:
            return e
        R,C,P,X=(np.asarray(row,np.float64) for row in state)
        v=np.asarray(v,np.float64)
        _,D,H=distortion(v,P[c],True)
        local=D@R[c]
        G=np.zeros((len(c),2,self.width))
        # 每台相机按方形像素约束只求一个焦距。横纵主点、双径向及双切向系数各自独立。
        H[:,:,0]+=H[:,:,1]
        for j in range(len(C)):
            use=c==j
            k=self.nlens+self.j*j
            G[use,:,k:k+self.j]=H[use][:,:,self.cols]
            G[use,:,3*j:3*j+3]=-D[use]@skew(v[use])
            if j in self.translation:
                b=3*(len(C)+self.translation.index(j))
                G[use,:,b:b+3]=-local[use]
        return e,G,local

    def move(self,state,g,t):
        R,C,P,X=(np.asarray(row,np.longdouble) for row in state)
        rot=g[:3*len(C)].reshape(-1,3).astype(np.longdouble)
        angle=np.sqrt((rot*rot).sum(1))[:,None,None]
        W=skew(rot).astype(np.longdouble)
        H=np.eye(3,dtype=np.longdouble)+np.sinc(angle/np.pi)*W+.5*np.sinc(.5*angle/np.pi)**2*(W@W)
        V=C.copy()
        if self.translation:
            V[list(self.translation)]+=g[3*len(C):self.nlens].reshape(-1,3)
        Q=P.copy()
        Q[:,self.cols]+=g[self.nlens:].reshape(-1,self.j)
        Q[:,1]=Q[:,0]
        return H@R,V,Q,X+t

    def loss(self,e):
        # 二维光滑绝对值损失。全部测量进入目标函数。
        length=np.sqrt(1.+np.sum(np.asarray(e,np.longdouble)**2,axis=1))
        return np.sum(self.weight*(length-1.)),np.asarray(1./length,np.float64)

    def verify(self):
        rng=np.random.default_rng(21)
        g=rng.normal(size=self.width)
        x=rng.normal(size=(self.n,3))
        eps=1.e-6
        a,b=(self.evaluate(self.move(self.initial,g*h,x*h),False) for h in (-eps,eps))
        _,G,L=self.evaluate(self.initial,True)
        err=np.max(np.abs((b-a)/(2*eps)-G@g-(L@x[self.i,:,None])[...,0]))
        if not np.isfinite(err) or err>5.e-5:
            raise ArithmeticError(('标定投影导数不一致',err))
        return float(err)

    def solve(self,trace):
        # 光滑L1正定像素曲率矩阵，按局部三维点做精确消元。保持标定变量、目标与梯度停止条件。
        state=self.initial
        damping=.001
        for step in range(100):
            e,G,L=self.evaluate(state,True)
            cost,w=self.loss(e)
            W=w[:,None,None]*np.eye(2)-w[:,None,None]**3*e[:,:,None]*e[:,None,:]
            Ji=L.transpose(0,2,1)
            W*=self.weight[:,None,None]
            grad=e*(self.weight*w)[:,None]
            A=sum_rows(Ji@W@L,self.i,self.n)
            U=sum_rows(Ji@W@G,self.i,self.n)
            b=sum_rows((Ji@grad[...,None])[...,0],self.i,self.n)
            H=G.reshape(-1,self.width).T@(W@G).reshape(-1,self.width)
            g=G.reshape(-1,self.width).T@grad.ravel()
            if np.linalg.matrix_rank(A).min()!=3:
                raise ArithmeticError('物点交会退化')
            B=U.reshape(-1,self.width).T
            S=H-B@np.linalg.solve(A,U).reshape(-1,self.width)
            d=np.sqrt(np.diag(S))
            if np.any(d<=0) or np.linalg.matrix_rank(S/d[:,None]/d)!=self.width:
                raise ArithmeticError('相机参数缺少独立约束')
            scale=np.sqrt(np.diagonal(A,axis1=1,axis2=2))
            gradient=max(np.max(np.abs(b)/scale),np.max(np.abs(g)/np.sqrt(np.diag(H))))
            if gradient<1.e-6:
                return state, float(gradient), float(np.linalg.cond(S/d[:,None]/d))
            for trial in range(24):
                D=A.copy()
                k=np.arange(3)
                D[:,k,k]*=1.+damping
                V=np.linalg.solve(D,np.concatenate([U,b[...,None]],axis=-1))
                F=B@V.reshape(-1,self.width+1)
                reduced=H+damping*np.diag(np.diag(H))-F[:,:-1]
                dc=np.linalg.solve(reduced,F[:,-1]-g)
                dx=-V@np.r_[dc,1.]
                candidate=self.move(state,dc,dx)
                # 正深度是优化的定义域。越出定义域的试探步不可接受，收缩信赖域，保留所有观测。
                r,c,p,x=candidate
                z=np.sum(r[self.c,2,:]*(x[self.i]-c[self.c]),axis=1)
                if not np.all(z>0) or np.any(p[:,:2]<=0):
                    damping*=10.
                    continue
                new,_=self.loss(self.evaluate(candidate,False))
                if not np.isfinite(new):
                    raise ArithmeticError('联合标定出现非有限目标函数')
                trace.append((step,trial,cost,new,damping,gradient,int(new<cost)))
                if new<cost:
                    state=candidate
                    damping/=3.
                    break
                damping*=10.
            else:
                raise ArithmeticError(('联合标定未找到下降方向',gradient,cost))
        raise ArithmeticError(('联合标定达到迭代上限',gradient,cost))


def verify_lens(P,sizes):
    # 半径为一的归一化圆盘包含整个传感器。雅可比的最小特征值下界为径向两本征值与切向扰动之差。
    for p,(w,h) in zip(P,sizes,strict=True):
        corners=np.array([[0.,0.],[w-1.,0.],[0.,h-1.],[w-1.,h-1.]])
        if not np.isfinite(p).all() or np.any(p[:2]<=0) or p[0]!=p[1] or p[8]!=0:
            raise ArithmeticError('镜头焦距或畸变模型不符合本版要求')
        r=np.linalg.norm((corners-p[2:4])/p[:2],axis=1).max()
        k1,k2=p[4:6]
        tau=np.linalg.norm(p[6:8])
        for a,b in ((k1,k2),(3*k1,5*k2)):
            z=np.clip(-a/(2*b),0.,1.)if b>0 else 0.
            if min(1.,1.+a+b,1.+a*z+b*z*z)<=6*tau:
                raise ArithmeticError('镜头在归一化圆盘上不能证明单射')
        if 1.+k1+k2-3*tau<=r:
            raise ArithmeticError('可逆范围不能覆盖所有图像角点')
