"""只用独立场地基准和开发段的黑点定义世界系和机体代理轴。"""
import numpy as np
from calib_scene import centers
from rigid_bundle import transform, ensure_rotation
from black_data import archive, report, load, holdout, CAMERAS
from black_replay import diagnostics


def gauges(solution, camera_path):
    """X 为第二主轴，Z 为主平面法线。若轴无法区分则停止，禁止借用已知飞机外形。"""
    if holdout(solution['frames']).any():
        raise ValueError('坐标定义不接受留出段')
    used = solution['ids'] >= 0
    t = np.isfinite(solution['pose']).all((1, 2))
    if not t.any() or used[~t].any():
        raise ValueError('需要开发时段的有效观测')
    T, body, pose = solution['T'], solution['body'], solution['pose'][t]
    ensure_rotation(pose[:, :, :3])
    origin = body.mean(0)
    centered = body-origin
    _, values, V = np.linalg.svd(centered, full_matrices=False)
    if (not np.isfinite(values).all() or len(values) != 3
            or np.any(-np.diff(values) <= 1e-8*values[0])):
        raise ValueError('构型主方向存在歧义')
    x = V[1].copy()
    extent = centered@x
    # 指向二阶主轴投影绝对值最大的身份，不声称已知机头方向。
    k = int(np.argmax(np.abs(extent)))
    x *= np.sign(extent[k])
    normal = V[2].copy()
    rays = centers(T)[None]-transform(pose, origin[None])
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    signed = np.sum(rays*(pose[:, :, :3]@normal)[:, None, :], axis=2)
    value = float(np.average(signed, weights=used[t].sum(2)))
    if abs(value) < 1e-8:
        raise ValueError('构型平面两侧的观测无法区分')
    normal *= np.sign(value)
    axes = np.stack((x, np.cross(normal, x), normal), axis=1)
    ensure_rotation(axes[None])
    scene = load(camera_path)
    if not (np.array_equal(scene['T'], T) and np.array_equal(scene['P'], solution['P'])
            and np.array_equal(scene['cameras'], CAMERAS)):
        raise ValueError('定义坐标所用机位不是同一套标定')
    coordinate = str(scene['coordinate_system'])
    if coordinate == 'external_survey':
        A = scene['external_from_base']
        if not np.allclose(scene['T_base'], T@A, atol=1e-10, rtol=0.):
            raise ValueError('基准变换与相机矩阵不一致')
        world = '四孔中心为原点，X 沿孔 0 到 1 与孔 3 到 2 的平均方向，Z 朝向相机侧，Y 按右手系。'
    elif coordinate == 'reference_camera':
        A = np.eye(4)
        world = '沿用独立相机文件给出的参考坐标系。'
    else:
        raise ValueError('不支持的参考系')
    if A.shape != (4, 4) or not np.array_equal(A[3], [0,0,0,1]):
        raise ValueError('需要完整的齐次坐标变换')
    ensure_rotation(A[None, :3, :3])
    description = (world+'黑点等权中心为机体代理原点，X 沿第二主轴向绝对投影最大的点 '
                   +f'K{k+1:04d}，Z 垂直主平面朝开发观测较多侧，Y 为 Z 叉乘 X。'
                   +'这些轴未用机头、机翼或重心定向。')
    return dict(origin=origin, axes=axes, external_from_world=A, eigen_scale=values,
                x_identity=k, side_score=abs(value), definition=description, source=coordinate)


def transform_solution(solution, basis):
    """同一刚体运动改用新坐标表达，同时检查每条测量的投影不变。"""
    origin, axes, A = (basis[k] for k in ('origin','axes','external_from_world'))
    pose = solution['pose']
    B = np.eye(4)
    B[:3,:3], B[:3,3] = axes, origin
    h = pose@B
    h[:,:,3] -= A[:3,3]
    moved = A[:3,:3].T@h
    shape = (solution['body']-origin)@axes
    fixed = dict(solution, T=solution['T']@A, pose=moved, body=shape)
    ensure_rotation(moved[np.isfinite(moved).all((1, 2)), :, :3])
    np.testing.assert_allclose(diagnostics(fixed), diagnostics(solution), rtol=0., atol=1e-7, equal_nan=True)
    return fixed


def release(solution, basis, dest):
    fixed = transform_solution(solution, basis)
    labels = np.array([f'K{i+1:04d}' for i in range(len(fixed['body']))])
    poses = np.isfinite(fixed['pose']).all((1,2))
    archive(dest, **dict(fixed, associations=fixed['ids'], ids=labels, solved=poses,
                         cameras=np.asarray(CAMERAS), holdout=holdout(fixed['frames'])))
    return fixed
