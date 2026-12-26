"""有限布置枚举和时钟灵敏度。所有设计值都是假设，不读取生成样例、标定或其他版本。"""
from itertools import combinations, product
import numpy as np

from geometry import aircraft_axes, compose_body, jacobian, information, rig, pose_observable
from evaluation import rigid_embeddings

# 所有长度、相机姿态、点数、安装位置均是本次可复算的设计变量。
FOCAL = 1600.
NOISE = .15
TARGET = np.array([0., 0., 8.])
POINTS = np.array([[.52, -.26, .0], [.52, .26, 0.], [-.52, -.26, .0],
                   [-.52, .26, 0.], [.31, .07, -.12], [-.21, -.04, .095],
                   [.025, -.46, .025], [-.12, .43, -.06]])
CAMERAS = np.array([[-1., 0., 0.], [1., 0., 0.], [0., -1.6, 0.], [0., 1.6, 0.],
                    [-2., -.8, .5], [2., .8, .5]])


def precision(c, p):
    if not pose_observable(c, p + TARGET):
        return dict(position_mm=None, attitude_deg=None)
    model = information(jacobian(*rig(c, TARGET), p, TARGET, FOCAL), NOISE)
    if model is None:
        return dict(position_mm=None, attitude_deg=None)
    cov = model[0]
    return dict(position_mm=float(1000*np.sqrt(np.trace(cov[:3, :3]))),
                attitude_deg=float(np.degrees(np.sqrt(np.trace(cov[3:, 3:])))))


def layout(row):
    xyz = POINTS[list(row)]
    masks = []
    for loss in (0, 1, 2):
        for keep in combinations(range(len(row)), len(row)-loss):
            p = xyz[list(keep)]
            mappings = rigid_embeddings(p, xyz)
            continuous = bool(len(p) < 3 or np.linalg.matrix_rank(p-p[0]) < 2)
            masks.append(dict(hidden=[row[i] for i in range(len(row)) if i not in keep],
                              count=len(mappings), mappings=mappings, continuous=continuous,
                              identifiable=not continuous and len(mappings) == 1,
                              **precision(CAMERAS[:4], p)))
    by_loss = []
    for loss in (0, 1, 2):
        sample = [m for m in masks if len(m["hidden"]) == loss]
        valid = [m for m in sample if m["identifiable"] and m["position_mm"] is not None]
        by_loss.append(dict(lost=loss, total=len(sample), unique=len(valid),
                            worst_deg=max((m["attitude_deg"] for m in valid), default=None),
                            worst_mm=max((m["position_mm"] for m in valid), default=None)))
    # 为每个未编码点给出刚体不变量。仅在模板完整、精确无噪声时使用。
    signatures = np.sort(np.linalg.norm(xyz[:, None]-xyz, axis=2), axis=1)[:, 1:]
    gap = min(np.linalg.norm(signatures[i]-signatures[j])
              for i,j in combinations(range(len(row)), 2))
    return dict(installation=row, signature_gap_m=float(gap), by_loss=by_loss, masks=masks)


def enumerate_designs():
    rows, choices = [], []
    for n in range(3, 9):
        same = [layout(idx) for idx in combinations(range(len(POINTS)), n)]
        rows.extend(same)
        # 固定点数，先最大化掉一、二点与完整可辨的组合数，再比较可辨情况下的最差角精度。
        def key(v):
            a = v["by_loss"]
            return (-a[0]["unique"], -a[1]["unique"], -a[2]["unique"],
                    max(s["worst_deg"] for s in a if s["worst_deg"] is not None), v["installation"])
        best = min((x for x in same if x["by_loss"][0]["unique"]), key=key)
        choices.append({k:v for k,v in best.items() if k != "masks"})
    configs, preferred = [], []
    for n in range(2, 7):
        same = []
        for idx in combinations(range(len(CAMERAS)), n):
            c = CAMERAS[list(idx)]
            rays = TARGET - c
            rays /= np.linalg.norm(rays, axis=1)[:, None]
            angles = [np.degrees(np.arccos(np.clip(rays[i] @ rays[j], -1, 1)))
                      for i,j in combinations(range(n), 2)]
            results = [dict(lost=i, **precision(np.delete(c, j, axis=0), POINTS))
                       for j,i in enumerate(idx)]
            same.append(dict(cameras=idx, min_angle_deg=float(min(angles)),
                             max_angle_deg=float(max(angles)), full=precision(c, POINTS),
                             loss=results, solvable=sum(x["position_mm"] is not None for x in results)))
        def rank(v):
            selected = [s for s in v["loss"] if s["position_mm"] is not None] + [v["full"]]
            return (-v["solvable"], max(s["position_mm"] for s in selected),
                    max(s["attitude_deg"] for s in selected), v["cameras"])
        configs.extend(same)
        preferred.append(min(same, key=rank))
    baseline = []
    for b in (.2, .5, 1., 2., 4.):
        baseline.append(dict(baseline_m=b, angle_deg=float(np.degrees(2*np.arctan(b/16))),
                             **precision(CAMERAS[:2]*b/2, POINTS)))
    return dict(camera_centers_m=CAMERAS.tolist(), candidate_points_m=POINTS.tolist(),
                origin_m=TARGET.tolist(), focal_px=FOCAL, sigma_px=NOISE,
                cameras=configs, preferred=preferred, baselines=baseline,
                layouts=rows, picks=choices)


def sync_fit(reference_ns, recorded_ns, exposure_ns, start_stamp):
    """在外部共同时标下用成对闪光事件估计偏移与漂移。起点时戳先换至中点。"""
    ref, rec = np.asarray(reference_ns), np.asarray(recorded_ns)
    if ref.ndim != 1 or rec.shape != ref.shape or len(ref) < 2:
        raise ValueError("至少两组对应事件")
    if ref.dtype.kind != "i" or rec.dtype.kind != "i":
        raise ValueError("时标必须为有符号整数纳秒")
    t = (ref - ref[0]) * 1e-9
    diff = (rec - ref) * 1e-3
    if start_stamp:
        diff += np.asarray(exposure_ns) / 2000.
    design = np.column_stack([np.ones(len(t)), t])
    if np.linalg.matrix_rank(design) != 2:
        raise ValueError("只有一个时刻，时钟漂移不可辨")
    beta = np.linalg.lstsq(design, diff, rcond=None)[0]
    residual = diff - design @ beta
    return dict(offset_us=float(beta[0]), drift_ppm=float(beta[1]),
                jitter_rms_us=float(np.sqrt(np.mean(residual**2))),
                residuals_us=residual.tolist())


def clocks():
    ref = 1_700_000_000_000_000_000 + np.arange(61, dtype=np.int64)*10**9
    delta = np.arange(61, dtype=np.int64)*20_000 + 750_000
    exposure = 500_000 + np.arange(61, dtype=np.int64)*10_000
    jitter = np.random.default_rng(491).integers(-50_000, 50_001, size=61)
    start = ref + delta - exposure//2
    tests = dict(ideal=sync_fit(ref, start, exposure, True),
                 mistaken_midpoint=sync_fit(ref, start, exposure, False),
                 noisy=sync_fit(ref, start+jitter, exposure, True))
    rows = []
    for b, speed, dt_us in product((.2, 1., 2., 4.), (0., 5., 20., 50., 100.),
                                   (-1000, 0, 100, 500, 1000, 1950, 2000, 2500)):
        # 两平行相机，目标沿基线正向匀速。右机晚拍会缩小视差。
        dx = speed * dt_us * 1e-6
        diff = (b*1e6 - speed*dt_us)*1e-6
        z = 8.
        disparity = FOCAL * diff/z
        rows.append(dict(baseline_m=b, speed_mps=speed, dt_us=dt_us, displacement_mm=1000*dx,
                         delta_px=FOCAL*dx/z, disparity_px=disparity,
                         bias_mm=1000*z*dx/diff if diff > 0 else None,
                         status="positive_depth" if diff>0 else "zero_disparity" if diff==0
                         else "negative_depth"))
    return dict(fits=tests, reference_ns=ref.tolist(), jitter_ns=jitter.tolist(),
                exposure_ns=exposure.tolist(), start_ns=start.tolist(), stereo=rows)


def axes_trial():
    # 标记系中机头向 +Y，右翼向 -X，翼中点不等于标记系原点。
    o, r = aircraft_axes([1, 3, 3], [1, 1, 3], [3, 2, 3], [-1, 2, 3])
    rw, tw = compose_body(r.T, [10, 0, 0], o, r)
    return dict(origin_m=o.tolist(), R_mb=r.tolist(), R_wb=rw.tolist(), t_wb_m=tw.tolist(),
                uncorrected_angle_deg=float(np.degrees(np.arccos((np.trace(r)-1)/2))), uncorrected_offset_m=float(np.linalg.norm(o)))
