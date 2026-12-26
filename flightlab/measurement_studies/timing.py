"""同一机位所有标记共享曝光和外参误差的协方差传播试验。"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from design import CAMERAS, TARGET, POINTS, FOCAL, NOISE
from geometry import rig
from precision import coverage, propagated, rays_to_pose, reference_uv, summary


def offsets(center, axes, p, delay, yaw, speed):
    """第二机全帧只取一个曝光误差和一个绕相机 y 轴的外参误差。"""
    nominal = reference_uv(center, axes, p)
    out = np.repeat(nominal[None], len(delay), axis=0)
    local = Rotation.from_rotvec(np.outer(yaw,[0.,1.,0.])).as_matrix() @ axes[1]
    actual = TARGET + p + delay[:,None,None]*speed*np.array([1.,0.,0.]) - center[1]
    q = np.einsum("nij,npj->npi", local, actual)
    if not np.all(q[...,2]>0):
        raise ValueError("移动后点在相机后方")
    out[:,1] = FOCAL * q[...,:2] / q[...,2:]
    return out


def uncertainty(folder, count=4096):
    c, r = rig(CAMERAS[:4], TARGET)
    p = POINTS
    base = propagated(c,r,p)[0]
    speed = 20.
    sigma_t, sigma_y = 50.e-6, float(np.radians(.002))
    # 用独立实测可以给出的时基与外参标准差构成两列扰动；数值试验假定二者独立、零均值。
    gains = []
    for h in (1e-2, 1e-3):
        u = np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])*h
        uv = offsets(c,r,p,u[:,0]*sigma_t,u[:,1]*sigma_y,speed)
        d, valid = rays_to_pose(c,r,uv,p)
        if not valid.all():
            raise ArithmeticError("微扰后视线无效")
        gains.append((d[:2]-d[2:]).T/(2*h))
    if np.max(abs(gains[0]-gains[1]))>1e-8:
        raise ArithmeticError("公共误差导数不收敛")
    gain = gains[-1]
    predicted = base + gain @ gain.T
    rng = np.random.default_rng(411)
    delay = rng.normal(0, sigma_t, count)
    yaw = rng.normal(0, sigma_y, count)
    nominal = offsets(c,r,p,delay,yaw,speed)
    uv = nominal + rng.normal(0,NOISE,nominal.shape)
    errors, valid = rays_to_pose(c,r,uv,p)
    result=dict(trials=count,seed=411,speed_mps=speed,sigma_clock_s=sigma_t,sigma_yaw_rad=sigma_y,
                failed=int((~valid).sum()),position_mm=summary(1000*np.linalg.norm(errors[:,:3],axis=1)),
                attitude_deg=summary(np.degrees(np.linalg.norm(errors[:,3:],axis=1))))
    detail=dict(errors=errors,valid=valid,delays_s=delay,yaw_rad=yaw,uv=uv,
                pixel_only_cov=base,shared_cov=predicted)
    for name,model in (("pixel_only",base),("shared",predicted)):
        row={}
        for key,idx in (("position",slice(0,3)),("attitude",slice(3,6)),("joint",slice(0,6))):
            row[key],detail[name+"_"+key]=coverage(errors[:,idx],model[idx,idx],valid)
        result[name]=row
    with (Path(folder)/"shared_uncertainty.npz").open("xb") as stream:
        np.savez(stream,**detail)
    return result
