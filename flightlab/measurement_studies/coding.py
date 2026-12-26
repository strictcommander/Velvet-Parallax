"""已独立测绘的黑点布局。对无编号三维观测枚举所有可行的保向刚体嵌入。"""
from itertools import combinations, permutations
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from design import POINTS
from evaluation import rigid_embeddings


def decode(points, template, sigma_m, confidence=.95):
    """返回可行对应集合。位置噪声独立同方差时，用全部坐标的置信球限制刚体拟合残差。"""
    points = np.asarray(points, dtype=float)
    template = np.asarray(template, dtype=float)
    if (points.ndim != 3 or points.shape[2]!=3 or template.ndim!=2 or template.shape[1]!=3
            or not np.isfinite(points).all() or not np.isfinite(template).all()):
        raise ValueError("需要一批有限三维观测和一个独立测绘模板")
    n = points.shape[1]
    if not 3<=n<=len(template)<=6 or not 0<confidence<1 or not np.isfinite(sigma_m) or sigma_m<=0:
        raise ValueError("枚举试验适用范围为三至六个点，标准差必须为正")
    if len(np.unique(template, axis=0))!=len(template):
        raise ValueError("安装点重合")
    mapping = np.array(list(permutations(range(len(template)), n)))
    y = template[mapping]
    centered = y - y.mean(axis=1, keepdims=True)
    x = points - points.mean(axis=1, keepdims=True)
    cross = x[:,None].swapaxes(-1,-2) @ centered[None]
    u, _, vt = np.linalg.svd(cross)
    reflected = np.linalg.det(u@vt)<0
    u[..., :, 2] *= np.where(reflected, -1., 1.)[..., None]
    residual = x[:,None] @ (u@vt) - centered[None]
    energy = (residual**2).sum(axis=(-2,-1))
    limit = float(sigma_m**2 * chi2.ppf(confidence, 3*n))
    valid = energy<=limit
    discrete = np.linalg.matrix_rank(centered)>=2
    return mapping, valid, energy, limit, discrete


def experiment(folder, repeats=64):
    """无先验身份重识别。只给解码器测得的无序点、测绘模板和噪声尺度。"""
    folder = Path(folder)
    folder.mkdir()
    layouts = {"rectangle":(0,1,2,3), "asymmetric4":(1,3,4,6), "asymmetric5":(0,2,4,5,7)}
    rng = np.random.default_rng(781)
    result = []
    for name, indices in layouts.items():
        template = POINTS[list(indices)]
        n = len(template)
        for lost in range(3):
            if n-lost < 3:
                result.append(dict(layout=name, missing=lost, status="continuous_rotation",
                                   combinations=n*(n-1)//2, attempts=0))
                continue
            for keep in combinations(range(n), n-lost):
                exact = rigid_embeddings(template[list(keep)],template)
                hidden = sorted(set(range(n))-set(keep))
                order = np.array([rng.permutation(keep) for _ in range(repeats)])
                rotation = Rotation.random(repeats, random_state=rng).as_matrix()
                translation = rng.uniform(-2, 2, (repeats,1,3))
                source = template[order] @ rotation + translation
                perturbation = rng.standard_normal(source.shape)
                for sigma_mm in (.5, 5., 25.):
                    sigma = sigma_mm / 1000
                    cloud = source + sigma*perturbation
                    mapping, feasible, energy, limit, discrete = decode(cloud, template, sigma)
                    # 固定所有输出后，才与保留的编号比较，拒绝从多解中挑选答案。
                    unique = (feasible.sum(axis=1)==1) & np.any(feasible & discrete, axis=1)
                    correct = (mapping[None] == order[:,None]).all(axis=2)
                    included = (feasible & correct).any(axis=1)
                    ambiguous = feasible.any(axis=1) & ~unique
                    none = ~feasible.any(axis=1)
                    prepared = dict(layout=name, installation=indices, missing=lost, hidden=hidden,
                                    sigma_mm=sigma_mm, exact_solutions=len(exact),
                                    attempts=repeats, true_in_set=int(included.sum()),
                                    unique_correct=int((included & unique).sum()),
                                    unique_wrong=int((~included & unique).sum()),
                                    ambiguous=int(ambiguous.sum()), no_match=int(none.sum()),
                                    squared_limit_m2=limit, status="evaluated")
                    if sum(prepared[k] for k in ("unique_correct","unique_wrong","ambiguous","no_match"))!=repeats:
                        raise ArithmeticError("分母核对失败")
                    if name=="rectangle" and unique.any():
                        raise ArithmeticError("对称点集不能唯一确定身份")
                    filename = f"mask_{len(result):03d}.npz"
                    with (folder/filename).open("xb") as stream:
                        np.savez_compressed(stream, observed=cloud, mapping=mapping, allowed=feasible,
                                            measured_order=order, fit_energy_m2=energy,
                                            rotation=rotation, translation=translation)
                    result.append(dict(prepared, detail=filename))
    return result
