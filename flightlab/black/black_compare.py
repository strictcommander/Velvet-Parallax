"""封存后只读对照。此模块没有被黑点求解器导入，不反馈任何参考量。"""
import json
from pathlib import Path
import argparse
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from black_data import checked, report, WORK, FRAMES, holdout, load
from black_export import angles, output
from rigid_bundle import ensure_rotation
from verify_geometry import distribution


def fit_frames(pose, reference):
    """同一个世界系变换和同一个机体系变换。拟合只用传入的共同有解开发帧。"""
    if len(pose)<3 or pose.shape!=reference.shape or pose.shape[1:]!=(3,4):
        raise ValueError('共同位姿不足以识别坐标变换')
    a,b = pose[:,:,:3], reference[:,:,:3]
    ensure_rotation(a)
    ensure_rotation(b)
    eye = np.eye(3)
    # 对应式 W A = B Qᵀ。线性齐次系统的最小奇异向量只决定初值。
    M = np.vstack([np.hstack([np.kron(eye,x.T),-np.kron(y,eye)]) for x,y in zip(a,b)])
    _,s,v = np.linalg.svd(M,full_matrices=False)
    if s[-2] <= np.finfo(float).eps*max(M.shape)*s[0]:
        raise ValueError('开发姿态的旋转激励不足，世界和机体方向无法同时确定')
    w0,r0 = v[-1].reshape(2,3,3)
    sign = np.sign(np.linalg.det(w0))
    if not sign or np.linalg.det(r0*sign)<=0:
        raise ValueError('坐标变换存在反射歧义')
    def orthogonal(m):
        left,_,right = np.linalg.svd(m*sign)
        return left@right
    init = np.stack([orthogonal(w0),orthogonal(r0).T])
    ensure_rotation(init)
    def residual(params):
        W,Q = Rotation.from_rotvec(params.reshape(2,3)).as_matrix()
        return (W@a@Q-b).ravel()
    fit = least_squares(residual,Rotation.from_matrix(init).as_rotvec().ravel(),method='lm',
                        ftol=1.e-12,xtol=1.e-12,gtol=1.e-12)
    if not fit.success or np.linalg.matrix_rank(fit.jac)<6:
        raise ArithmeticError('旋转坐标配准不可辨识')
    W,Q = Rotation.from_rotvec(fit.x.reshape(2,3)).as_matrix()
    # 三维单位必须预先统一为米，不调比例，不拟合逐帧位移。
    D = np.concatenate([W@a,np.broadcast_to(eye,a.shape)],axis=2).reshape(-1,6)
    rhs = reference[:,:,3]-pose[:,:,3]@W.T
    vec,_,rank,sd = np.linalg.lstsq(D,rhs.ravel(),rcond=None)
    if rank!=6:
        raise ArithmeticError('机体原点和世界原点不能分开求解')
    return dict(W=W,Q=Q,body_offset_m=vec[:3],translation_m=vec[3:],
                singular_rotation=s,singular_translation=sd,fit_count=len(pose))


def transform_reference(pose, params):
    W,Q,d,t = [params[k] for k in ('W','Q','body_offset_m','translation_m')]
    pred = np.empty_like(pose,dtype=float)
    pred[:,:,:3] = W@pose[:,:,:3]@Q
    pred[:,:,3] = (pose[:,:,:3]@d+pose[:,:,3])@W.T+t
    return pred


def differences(pose, reference, no_white, contour):
    """原始帧逐行保留，坐标变换外推至所有时刻，按是否参与配准分开报告。"""
    n = len(FRAMES)
    for values in (pose,reference):
        if values.shape!=(n,3,4):
            raise ValueError('位姿长度或维数不对')
        valid = np.isfinite(values).all((1,2))
        if not np.isnan(values[~valid]).all():
            raise ValueError('缺失值必须整帧留空')
        ensure_rotation(values[valid,:,:3])
    for flag in (no_white,contour):
        if flag.shape!=(n,) or flag.dtype.kind!='b':
            raise ValueError('对照分组必须覆盖原始时间轴')
    solved = np.isfinite(pose[:,0,0])
    known = np.isfinite(reference[:,0,0])
    ok = solved & known
    held = holdout(FRAMES)
    train = ok & ~held
    params = fit_frames(pose[train],reference[train])
    pred = transform_reference(pose,params)
    d = (pred[:,:,3]-reference[:,:,3])*1000.
    dist = np.linalg.norm(d,axis=1)
    rot = np.full(n,np.nan)
    rot[ok] = np.degrees(Rotation.from_matrix(pred[ok,:,:3]@reference[ok,:,:3].transpose(0,2,1)).magnitude())
    euler = np.full((n,3),np.nan)
    for i in np.flatnonzero(ok):
        a,b = [np.asarray(angles(x),float) for x in (pred[i],reference[i])]
        euler[i] = (a-b+180.)%360.-180.
    groups = dict(all=np.ones(n,bool), development=~held, holdout=held, no_white=no_white,
                  contour=contour, both=no_white&contour, white_present=~no_white,
                  holdout_no_white=held&no_white, holdout_contour=held&contour)
    summaries = {}
    for key,sel in groups.items():
        summaries[key] = dict(expected=int(sel.sum()), black=int(solved[sel].sum()),
             reference=int(known[sel].sum()), common=int(ok[sel].sum()),
             position_mm=distribution(dist[sel]), rotation_deg=distribution(rot[sel]),
             axes_mm=[distribution(np.abs(v[sel])) for v in d.T],
             euler_deg=[distribution(np.abs(v[sel])) for v in euler.T])
    return params, summaries, np.column_stack([solved,known,train,d,dist,euler,rot])


def compare(root, ref_file, dest):
    """参考文件采用独立导出的米制右手位姿，只允许在封存文件已经写成后读取。"""
    root = Path(root).resolve(strict=True)
    seal = json.loads(checked(root/'封存.json').read_text(encoding='utf-8'))
    if seal['version']!='v11' or not seal['sealed'] or seal['images']!=len(seal['protocol']['settings']['cameras'])*len(FRAMES):
        raise ValueError('不接受未完成的黑点成果')
    out = Path(dest).resolve()
    if not out.is_relative_to(WORK.resolve()) or out.is_relative_to(root):
        raise ValueError('比较必须另建目录，不可写回黑点成果')
    data = load(root/'纯黑点成果'/'全段世界坐标.npz',fields=['frames','pose'])
    ref = load(ref_file,fields=['frames','pose','no_white','contour','unit'])
    for item in (data,ref):
        np.testing.assert_array_equal(item['frames'],FRAMES)
    n,c = ref['no_white'],ref['contour']
    if str(ref['unit'])!='m' or n.sum()!=179 or c.sum()!=231:
        raise ValueError('参考单位或预注册分组计数不符')
    params, subsets, rows = differences(data['pose'],ref['pose'],n,c)
    out.mkdir(parents=True,exist_ok=False)
    with output(out,'逐帧对照.csv','帧号,留出,原无白点,原轮廓,黑点有解,参考有解,参与配准,差X_mm,差Y_mm,差Z_mm,位置差_mm,横滚差_deg,俯仰差_deg,偏航差_deg,旋转距离_deg') as write:
        for k,f in enumerate(FRAMES):
            write([f,int(holdout(f)),int(n[k]),int(c[k]),*rows[k,:3].astype(int),*rows[k,3:]])
    report(out/'对照统计.json',dict(black_sealed=seal['sealed'],reference=ref_file,
           alignment=params,metrics=subsets,
           method=['仅用开发段共同有解帧，最小化两套旋转矩阵之差，再解固定世界原点和机体偏移。',
                   'R比对 = W R黑 Q，X比对 = W (X黑 + R黑 d) + t。不能缩放或逐帧调参数。',
                   '差值取变换后黑点减参考，欧拉角回绕到正负180度。三维旋转距离不依赖欧拉角参数化。',
                   '参考并非独立的三维真值。原无白点与原轮廓组允许交叉，仅分组报告。']))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('ref_file',type=Path)
    parser.add_argument('dest',type=Path)
    args = parser.parse_args()
    compare(args.root,args.ref_file,args.dest)
