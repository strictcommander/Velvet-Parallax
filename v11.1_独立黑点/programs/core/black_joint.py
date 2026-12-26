"""联合求每个黑点、每个时刻的刚体位姿和多机标定。固定观测，不插补时间序列。"""
import numpy as np
from scipy.linalg import solve
from calib_systematic import Profile, identity_input, validate_anchor, stats
from calib_optics import triangulate, project, camera_frame
from calib_identify import station
from calib_anchor import world
from calib_scene import centers, points
from rigid_bundle import loss2, ensure_rotation
from black_data import CAMERAS


class Joint(Profile):
    """以首机、首对基线和一个已解时刻消除世界和机体坐标的自由度。"""
    def __init__(self, *args, fixed, scale, **kw):
        super().__init__(*args, **kw)
        self.fixed = fixed
        self.scale = scale
        self.m = len(self.initial[0])
        self.n = len(self.sizes)
        if not 0 <= fixed < self.n or scale <= 0:
            raise ValueError('固定时刻或像素尺度无效')

    def move(self, state, dp, ds):
        b, T, P, H = self.step(state, ds[:self.d], dp)
        return b + ds[self.d:].reshape(-1,3), T, P, H

    def cost(self, state):
        r = self.terms(state)
        loss = loss2(np.sum(r*r, axis=1), self.scale)[0]
        return float(loss.sum()+np.sum(self.static_terms(state)**2))

    def system(self, state):
        # 每个像素只关联一个三维黑点、一个机位和一个姿态。
        residual, J = self.terms(state, True)
        n, m, d = self.n, self.m, self.d
        f, b = self.frame, self.label
        D = d+3*m
        u = np.zeros((n,6,6))
        g = np.zeros((n,6))
        W = np.zeros((n,6,D))
        V = np.zeros((D,D))
        q = np.zeros(D)
        Z = W[:,:,d:].reshape(n,6,m,3).transpose(0,2,1,3)
        view = V[d:,:d].reshape(m,3,d)
        diag = np.zeros((m,3,3))
        loss, weight = loss2(np.sum(residual**2, axis=1), self.scale)
        H = state[-1][:,:,:3]
        for a in range(0,len(f),16384):
            s = slice(a, a+16384)
            t, k = f[s], b[s]
            e, w = residual[s], weight[s]
            grad = e*w[:,None]
            # 使用伪 Huber 的二维曲率矩阵。每项都进入法方程。
            curvature = (np.eye(2)-grad[:,:,None]*grad[:,None,:]/self.scale**2)*w[:,None,None]
            A, C = J[s,:,:6], J[s,:,6:]
            B = A[:,:,3:6] @ H[t]
            U = A.transpose(0,2,1) @ curvature
            M = B.transpose(0,2,1) @ curvature
            np.add.at(u,t,U@A)
            np.add.at(g,t,(A.transpose(0,2,1)@grad[:,:,None])[:,:,0])
            np.add.at(W[:,:,:d],t,U@C)
            np.add.at(Z,(t,k),U@B)
            np.add.at(diag,k,M@B)
            np.add.at(view,k,M@C)
            np.add.at(q[d:].reshape(m,3),k,(B.transpose(0,2,1)@grad[:,:,None])[:,:,0])
            flat = C.reshape(-1,d)
            q[:d] += flat.T@grad.ravel()
            V[:d,:d] += flat.T@(curvature@C).reshape(-1,d)
        V[:d,d:] = V[d:,:d].T
        l = np.arange(m)
        V[d:,d:].reshape(m,3,m,3)[l,:,l,:] = diag
        se, G = self.static_terms(state, True)
        F = G.reshape(-1,d)
        V[:d,:d] += F.T@F
        q[:d] += F.T@se.ravel()
        if (np.any(np.linalg.matrix_rank(u)<6) or np.any(np.linalg.matrix_rank(diag)<3)):
            raise ArithmeticError('局部深度或位姿不可观测')
        g[self.fixed] = 0.
        W[self.fixed] = 0.
        return float(loss.sum()+(se*se).sum()),u,g,W,V,q

    def step_schur(self, system, damping):
        _,u,g,W,V,q = system
        local = u.copy()
        i = np.arange(6)
        local[:,i,i] *= 1+damping
        pack = np.linalg.solve(local,np.concatenate([g[:,:,None],W],axis=-1))
        D = len(q)
        reduced = W.reshape(-1,D).T @ pack.reshape(-1,D+1)
        R = V - reduced[:,1:]
        R[np.diag_indices(D)] += damping*np.diag(V)
        R = (R+R.T)*.5
        diag = np.sqrt(np.diag(R))
        if not np.all(diag>0):
            raise ArithmeticError('构型与相机参数没有独立约束')
        normal = R/diag[:,None]/diag[None,:]
        ds = solve(normal,(reduced[:,0]-q)/diag,assume_a='pos')/diag
        dp = -pack @ np.r_[1.,ds]
        gain = -((dp*g).sum()+ds@q)+damping*((dp**2*np.diagonal(u,axis1=1,axis2=2)).sum()+ds**2@np.diag(V))
        return dp, ds, float(gain)

    def check_direction(self, state, system):
        _,u,g,W,V,q = system
        rng = np.random.default_rng(937)
        dp = rng.normal(size=g.shape)
        dp[self.fixed] = 0.
        ds = rng.normal(size=q.shape)
        ds[:self.d] *= 0.1
        first = float(2*((g*dp).sum()+q@ds))
        eps = 1.e-8
        values = [self.cost(self.move(state,dp*x,ds*x)) for x in (-eps,eps)]
        diff = (values[1]-values[0])/(2*eps)
        error = abs(diff-first)/(1+abs(first))
        if error>1.e-5:
            raise ArithmeticError(('联合梯度自检失败',error))
        return error

    def fit_all(self, steps=35):
        state = self.initial
        trace = []
        lam = 1.e-4
        for iteration in range(steps):
            system = self.system(state)
            if not iteration:
                relative = self.check_direction(state,system)
            value = system[0]
            trace.append(value)
            dp,ds,improvement = self.step_schur(system,0.)
            if improvement < -1.e-8 or not np.isfinite(improvement):
                raise ArithmeticError('联合步异常')
            if improvement <= value*1.e-9:
                ensure_rotation(state[-1][:,:,:3])
                return state, dict(steps=trace,gradient_error=relative,improvement=improvement)
            factor = 2.
            for _ in range(16):
                if not lam:
                    raise ArithmeticError('阻尼越界')
                dp,ds,gain = self.step_schur(system,lam)
                trial = self.move(state,dp,ds)
                new = self.cost(trial)
                if new<value and gain>0:
                    state = trial
                    lam *= max(1./3.,1.-(2*(value-new)/gain-1.)**3)
                    break
                lam *= factor
                factor *= 2.
            else:
                raise ArithmeticError('联合步未下降')
        raise ArithmeticError(('联合迭代未收敛',trace))


def adjust(data, path, fixed, *, method='EKD', scale=.8, static_weight=4.):
    f,H,T,P,B,x,used = identity_input(data)
    T0,_,names,A,S = station(path)
    validate_anchor(T,T0)
    sel = np.flatnonzero(f[used]==fixed)
    if len(sel)!=1:
        raise ValueError('固定帧缺少独立姿态')
    model = Joint(B,T,P,x[used],H[used],method,landmarks=A,static_weight=static_weight,
                  fixed=int(sel[0]),scale=scale)
    state, info = model.fit_all()
    body, t, p, pose = state
    before = model.terms(model.initial)
    after = model.terms(state)
    baseline = validate_anchor(t,T0)
    for lens in p:
        points(np.array([[a,b] for a in (0.,2047.5,4095.) for b in (0.,1499.5,2999.)]),lens)
    X,e = triangulate(A,t,p)
    tb,R = world(X,names,t)
    camera_frame(tb,p)
    Y = (X-R[:3,3])@R[:3,:3]
    check = project(X,t,p)[0]
    np.testing.assert_allclose(check,project(Y,tb,p)[0],rtol=0,atol=1.e-8)
    b = np.linalg.norm(check-S,axis=-1)
    np.testing.assert_array_equal(np.isfinite(e),np.isfinite(b))
    camera = dict(T=t,P=p,T_base=tb,external_from_base=R,cameras=np.array(CAMERAS),
        coordinate_system='external_survey',anchors=np.array(names),xyz=X,xyz_base=Y,
        obs_A=A,obs_B=S,frames=f[used],static_A_error=e,static_B_error=b)
    info.update(before=stats(before), after=stats(after), baseline=baseline, method=method,
                static_B=stats((check-S)[np.isfinite(b)]), fixed=fixed, scale=scale,
                camera_shift_mm=1000*np.linalg.norm(centers(t)-centers(T),axis=1),
                body_shift_mm=np.percentile(1000*np.linalg.norm(body-B,axis=1),[50,95,100]),
                old_camera=[stats(before[model.cam==k]) for k in range(len(T))],
                new_camera=[stats(after[model.cam==k]) for k in range(len(T))])
    output = dict(data,T=t,P=p,body=body,pose=H.copy())
    output['pose'][used] = pose
    return output, camera, info
