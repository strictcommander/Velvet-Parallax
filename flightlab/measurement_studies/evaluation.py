"""冻结后的独立评测。输入按每台相机的曝光中点逐行对应，不重排身份。"""
from collections import Counter, defaultdict
from math import atan2, degrees, isfinite, floor
import numpy as np


def _check(value, message):
    if not value:
        raise ValueError(message)


def _id(x):
    _check(type(x) in (str, int) and x != "", "标识必须是非空字符串或整数")
    return x


def _scalar(x):
    _check(type(x) in (float, int) and isfinite(x), "必须是有限数")
    return x


def _array(x, shape):
    a = np.asarray(x)
    _check(a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all(),
           f"需要有限数数组，形状 {shape}")
    return a.astype(float)


def _R(x):
    a = _array(x, (3, 3))
    _check(np.linalg.norm(a.T @ a - np.eye(3)) < 1e-8 and np.linalg.det(a) > 0,
           "旋转矩阵必须属于 SO(3)")
    return a


def rotation_error_deg(pred, ref):
    a = _R(pred) @ _R(ref).T
    return degrees(atan2(float(np.linalg.norm(a - a.T)) / np.sqrt(2),
                         float(np.trace(a)) - 1))


def _stats(xs):
    if not xs:
        return {"n": 0, "median": None, "p95": None, "max": None}
    q = np.percentile(xs, (50, 95, 100))
    return dict(n=len(xs), median=float(q[0]), p95=float(q[1]), max=float(q[2]))


def _ratio(n, d):
    return n / d if d else None


def observable(camera_centers, point_xyz):
    """仅判断同一时刻同一空间点是否能由至少两条独立射线交会。"""
    rays = []
    for center in camera_centers:
        ray = _array(point_xyz, (3,)) - _array(center, (3,))
        length = np.linalg.norm(ray)
        _check(length > 0, "点与机心重合")
        rays.append(ray / length)
    return len(rays) >= 2 and bool(np.linalg.matrix_rank(rays) >= 2)


def rigid_embeddings(visible_xyz, full_xyz, atol_m=1e-10):
    """枚举可见点行到完整点行的保向刚体对应，容差为全部残差的二范数。
    一点或共线点虽有离散对应，仍存在连续姿态歧义。
    """
    _check(_scalar(atol_m) > 0, "距离判等容差应为正")
    x = _array(visible_xyz, (len(visible_xyz), 3))
    y = _array(full_xyz, (len(full_xyz), 3))
    for a in (x, y):
        _check(len(a) and len(np.unique(a, axis=0)) == len(a), "点集必须非空且无重合点")
    if len(x) > len(y):
        return []
    dx = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    dy = np.linalg.norm(y[:, None] - y[None, :], axis=2)
    xc = x - x.mean(axis=0)
    mappings = []

    def visit(mapping):
        i = len(mapping)
        if i == len(x):
            yc = y[mapping] - y[mapping].mean(axis=0)
            u, _, vt = np.linalg.svd(xc.T @ yc)
            # 三维镜像不允许，平面点绕面内直线翻转仍能由正旋转实现。
            if np.linalg.det(u @ vt) < 0:
                u[:, -1] *= -1
            if np.linalg.norm(xc @ (u @ vt) - yc) <= atol_m:
                mappings.append(tuple(mapping))
            return
        possible = np.ones(len(y), dtype=bool)
        for j, k in enumerate(mapping):
            possible[k] = False
            possible &= np.abs(dy[k] - dx[j, i]) <= 2 * atol_m
        for target in np.flatnonzero(possible):
            visit(mapping + [int(target)])

    visit([])
    return mappings


def _domains(points):
    """真值行段是遮挡和裁切之后的离散支持域。未给出域时不猜身份。"""
    spans = defaultdict(list)
    verified = True
    for pid, p in points.items():
        runs = p.get("support_runs")
        if runs is None:
            verified = False
            continue
        _check(isinstance(runs, list), "支持域必须是行段列表")
        for v, a, b in runs:
            _check(all(type(k) is int for k in (v, a, b)) and v >= 0 and 0 <= a < b,
                   "支持域必须使用非负整数像素和右开区间")
            spans[v].append((a, b, pid))
    return verified, spans


def _index(rows):
    result = {}
    for row in rows:
        k = _id(row["camera_id"]), _id(row["frame_id"])
        _check(k not in result, f"重复相机帧 {k}")
        _check(type(row["timestamp_ns"]) is int, "公开时刻必须为整数纳秒")
        _check(isinstance(row["points"], list), "points 必须是列表")
        result[k] = row
    return result


def _pose(ref, pred, item, coverage):
    for key, name, radius in (
        ("R_wb", "attitude_error_deg", "attitude_radius_deg"),
        ("t_wb_m", "position_error_m", "position_radius_m"),
    ):
        item[name] = None
        item[key + "_output"] = pred.get(key) is not None
        item[key + "_reference"] = ref.get(key) is not None
        validate = _R if key == "R_wb" else lambda v: _array(v, (3,))
        if ref[key] is not None:
            truth = validate(ref[key])
        if pred.get(key) is None:
            _check(pred.get(radius) is None, "区间缺少对应位姿")
            continue
        estimate = validate(pred[key])
        if pred.get(radius) is not None:
            level = _scalar(pred["confidence"])
            r = _scalar(pred[radius])
            _check(0 < level < 1 and r >= 0, "置信度或区间半径不合法")
            item[radius] = r
            item["confidence"] = level
        if ref[key] is None:
            continue
        err = (rotation_error_deg(estimate, truth) if key == "R_wb" else
               float(np.linalg.norm(estimate - truth)))
        item[name] = err
        if pred.get(radius) is not None:
            item[radius + "_covered"] = err <= r
            coverage[name, level].append(int(err <= r))


def _triangulate(groups):
    result = []
    for (frame, pid), views in groups.items():
        times = defaultdict(list)
        for v in views:
            times[v["t_mid_ns"]].append(v)
        acquired = [v["camera_id"] for v in views if not v["dropped"]]
        frame_seen = [v for v in views if v["visible"] and not v["dropped"]]
        asynchronous = len({v["t_mid_ns"] for v in frame_seen}) > 1
        for t, group in times.items():
            a = group[0]["xyz_w_m"]
            _check(all(np.allclose(a, v["xyz_w_m"], atol=1e-10, rtol=0) for v in group),
                   "同一物理点同时刻的世界坐标不一致")
            seen = [v for v in group if v["visible"] and not v["dropped"]]
            correct = [v for v in seen if v["correct"] is True]
            geometry = observable([v["C_w_m"] for v in seen], a)
            matched = observable([v["C_w_m"] for v in correct], a)
            if not matched and any(v["correct"] is None for v in seen):
                matched = None if geometry else False
            reason = ("observable" if geometry else "collinear" if len(seen) >= 2
                      else "different_exposure_times" if asynchronous and len(seen) == 1
                      else "insufficient_views")
            result.append(dict(frame_id=frame, point_id=pid, t_mid_ns=t,
                               frame_cameras=acquired, asynchronous=asynchronous,
                               available_cameras=[v["camera_id"] for v in seen],
                               observable=geometry, reason=reason, matched_observable=matched))
    return result


def score_records(truth, predictions, best=None):
    """truth 与 predictions 为逐机帧列表。best 仅接受外部已确认同口径的历史有效数。"""
    refs, preds = _index(truth), _index(predictions)
    _check(refs and preds.keys() <= refs.keys(), "真值为空或预测含未知帧")
    _check(best is None or type(best) is int and best >= 0, "历史有效数非法")
    rows, observations, targets = [], [], []
    coverage, groups = defaultdict(list), defaultdict(list)
    prior, hidden, pending, returns, time_seen = {}, defaultdict(set), {}, [], set()
    _check(all(type(row["t_mid_ns"]) is int for row in refs.values()), "真值时刻必须为整数纳秒")
    for k, ref in sorted(refs.items(), key=lambda x: x[1]["t_mid_ns"]):
        cam, frame = k
        t = ref["t_mid_ns"]
        _check((cam, t) not in time_seen, "同机存在两个相同曝光中点")
        time_seen.add((cam, t))
        dropped = ref.get("dropped", False)
        _check(type(dropped) is bool, "dropped 必须是布尔值")
        pred = preds.get(k, {})
        _check(not pred or pred["timestamp_ns"] == ref["timestamp_ns"], f"预测公开时刻错误 {k}")
        _check(not dropped or not pred, f"掉线帧不应有预测 {k}")
        base = dict(camera_id=cam, frame_id=frame, timestamp_ns=ref["timestamp_ns"], t_mid_ns=t)
        elapsed = pred.get("elapsed_ns")
        _check(elapsed is None or type(elapsed) is int and elapsed >= 0, "耗时必须是非负整数纳秒")
        row = dict(base, dropped=dropped, prediction_present=bool(pred), elapsed_ns=elapsed)
        _pose(ref, pred, row, coverage)
        rows.append(row)
        points = {}
        for p in ref["points"]:
            pid = _id(p["point_id"])
            _check(pid not in points and type(p["visible"]) is bool, "真值 ID 重复或可见性非法")
            points[pid] = p
            if p["visible"] or p.get("uv_px") is not None:
                _array(p["uv_px"], (2,))
            _check(not (dropped and p["visible"]), "掉线帧不能标为可见")
        verified, spans = _domains(points)
        claims, tracks = Counter(), Counter()
        start = len(observations)
        hits = defaultdict(list)
        ambiguous = Counter()
        for p in pred.get("points", []):
            pid = p["point_id"]
            track = p.get("track_id")
            if pid is not None:
                claims[_id(pid)] += 1
            if track is not None:
                tracks[_id(track)] += 1
            xy = _array(p["uv_px"], (2,))
            u, v = (floor(z + 0.5) for z in xy)
            ids = list(dict.fromkeys(q for a,b,q in spans[v] if a <= u < b)) if verified else []
            if len(ids) > 1:
                ambiguous.update(ids)
            physical = ids[0] if len(ids) == 1 else None
            declared = points.get(pid, {}).get("uv_px")
            err = None if declared is None else float(np.linalg.norm(xy - declared))
            status = ("unverified" if not verified else "unassigned" if not ids else
                      "ambiguous" if len(ids) > 1 else "center_invisible" if not points[physical]["visible"]
                      else "unnamed" if pid is None else "correct" if physical == pid else "wrong_id")
            obs = dict(base, point_id=pid, track_id=track, uv_px=xy.tolist(), candidates=ids,
                       physical_id=physical, declared_error_px=err, status=status,
                       physical_error_px=None if physical is None or points[physical].get("uv_px") is None else
                       float(np.linalg.norm(xy - points[physical]["uv_px"])))
            observations.append(obs)
            if physical is not None:
                hits[physical].append(obs)
        for obs in observations[start:]:
            obs["duplicate_claim"] = claims[obs["point_id"]] > 1
            obs["duplicate_track"] = tracks[obs["track_id"]] > 1
            obs["duplicate_hit"] = len(hits[obs["physical_id"]]) > 1
            obs["duplicate"] = (obs["duplicate_claim"] or obs["duplicate_track"] or
                                obs["duplicate_hit"])
            obs["outside_support"] = not obs["candidates"] if verified else None
            obs["unnamed"] = obs["point_id"] is None
            obs["unknown_claim"] = not obs["unnamed"] and obs["point_id"] not in points
            if obs["duplicate"] and obs["status"] == "correct":
                obs["status"] = "duplicate"
        for pid, p in points.items():
            key = cam, pid
            available = p["visible"] and not dropped
            found = hits[pid]
            if not available and key in prior:
                pending.pop(key, None)
                cause = "dropped" if dropped else p.get("reason")
                _check(cause is None or isinstance(cause, str), "不可见原因必须为字符串或空")
                hidden[key].add(cause)
            unique = len(found) == 1 and not found[0].get("duplicate")
            correct = (found[0]["status"] == "correct" if unique else False)
            if available and not verified:
                correct = None
            record = dict(base, point_id=pid, visible=p["visible"], reason=p.get("reason"),
                          glare=p.get("glare"), frame_glare=ref.get("glare"),
                          dropped=dropped, xyz_w_m=_array(p["xyz_w_m"], (3,)).tolist(),
                          C_w_m=_array(ref["C_w_m"], (3,)).tolist(), correct=correct,
                          hits=len(found) if verified else None, track_switch=None,
                          ambiguous_hits=ambiguous[pid] if verified else None,
                          id_switch=None, first_return=available and key in hidden, first_redetection=False,
                          correct_error_px=found[0]["physical_error_px"] if correct else None)
            if record["first_return"]:
                reasons = sorted(hidden.pop(key), key=lambda r: (r is not None, r))
                event = dict(base, point_id=pid, reasons=reasons, first_return_correct=correct,
                             redetected_frame_id=None, redetected_correct=None, delay_ns=None)
                returns.append(event)
                pending[key] = event
            if unique and available:
                if key in pending:
                    event = pending.pop(key)
                    record["first_redetection"] = True
                    event.update(redetected_frame_id=frame, redetected_correct=correct,
                                 delay_ns=t - event["t_mid_ns"])
                # 两类编号各自比较最近两次有编号且唯一匹配的观测，绝不互相代替。
                previous = prior.setdefault(key, {})
                for name, switch in (("track_id", "track_switch"), ("point_id", "id_switch")):
                    value = found[0][name]
                    if value is not None:
                        if name in previous:
                            record[switch] = value != previous[name]
                        previous[name] = value
            targets.append(record)
            groups[frame, pid].append(record)
    tri = _triangulate(groups)
    visible = [v for v in targets if v["visible"]]
    complete = bool(visible) and all(v["correct"] is not None for v in visible)
    correct = [v for v in visible if v["correct"]]
    first = [v for v in visible if v["first_return"]]
    eligible = [v for v in tri if v["observable"]]
    solved = sum(v["matched_observable"] is True for v in eligible)
    statuses = Counter(v["status"] for v in observations)
    n = len(correct) if complete else None
    if best is not None:
        _check(best <= len(visible), "历史基线超过当前可见真值分母，请检查口径")
    b = max(best or 0, n) if n is not None else best
    within = sum(v["correct_error_px"] <= 1 for v in correct)
    declared = [v["declared_error_px"] for v in observations if v["declared_error_px"] is not None]
    localized = [v for v in observations if v["physical_id"] is not None
                 and v["status"] != "center_invisible"]
    physical_errors = [v["physical_error_px"] for v in localized]
    matrix = Counter((v["physical_id"], v["point_id"]) for v in localized if not v["unnamed"])
    id_comparisons = sum(v["id_switch"] is not None for v in visible)
    track_comparisons = sum(v["track_switch"] is not None for v in visible)
    causes = defaultdict(list)
    for event in returns:
        causes[tuple(event["reasons"])].append(event)
    reacquisition = [
        dict(reasons=list(key), reappearances=len(events),
             first_return_correct=sum(e["first_return_correct"] is True for e in events),
             redetected=sum(e["redetected_frame_id"] is not None for e in events),
             first_redetection_correct=sum(e["redetected_correct"] is True for e in events),
             delay_ns=_stats([e["delay_ns"] for e in events if e["delay_ns"] is not None]))
        for key, events in causes.items()]
    acquired = sum(not v["dropped"] for v in rows)
    positions = sum(v["t_wb_m_output"] for v in rows)
    attitudes = sum(v["R_wb_output"] for v in rows)
    summary = dict(
        acquired_camera_frames=acquired, position_outputs=positions, attitude_outputs=attitudes,
        position_output_rate=_ratio(positions, acquired), attitude_output_rate=_ratio(attitudes, acquired),
        confusion_matrix=[dict(physical_id=q, point_id=p, count=count)
                          for (q, p), count in matrix.items()],
        reacquisition=reacquisition if complete else None,
        camera_frames=len(rows), dropped_frames=sum(v["dropped"] for v in rows),
        missing_frames=sum(not v["dropped"] and not v["prediction_present"] for v in rows),
        truth_visible=len(visible), predictions=len(observations),
        identity_verified=complete,
        unnamed_predictions=sum(v["unnamed"] for v in observations),
        unnamed_matches=statuses["unnamed"] if complete else None,
        physical_error_px=_stats(physical_errors),
        physical_fraction_within_1px=_ratio(sum(e <= 1 for e in physical_errors), len(physical_errors)),
        verified_visible=sum(v["correct"] is not None for v in visible),
        correct_verified_subset=len(correct), status_counts=dict(statuses),
        N=n, B=b, history_best=best, first_baseline=n is not None and best is None,
        N_over_B=_ratio(n, b) if n is not None else None,
        meets_95=20*n >= 19*b if n is not None and b else None,
        recognition_rate=_ratio(n, len(visible)) if n is not None else None,
        wrong_id=statuses["wrong_id"] if complete else None,
        missed=sum(v["hits"] == 0 and not v["ambiguous_hits"] for v in visible) if complete else None,
        ambiguous_only=sum(v["hits"] == 0 and v["ambiguous_hits"] > 0 for v in visible) if complete else None,
        id_comparisons=id_comparisons if complete else None,
        track_comparisons=track_comparisons if complete else None,
        id_switches=sum(v["id_switch"] is True for v in visible) if complete and id_comparisons else None,
        track_switches=sum(v["track_switch"] is True for v in visible) if complete and track_comparisons else None,
        reappearances=len(first) if complete else None,
        reacquired=sum(v["correct"] is True for v in first) if complete else None,
        correct_within_1px=within if complete else None,
        correct_fraction_within_1px=_ratio(within, len(correct)) if complete else None,
        truth_fraction_within_1px=_ratio(within, len(visible)) if complete else None,
        correct_error_px=_stats([v["correct_error_px"] for v in correct]),
        declared_error_px=_stats(declared),
        declared_fraction_within_1px=_ratio(sum(x <= 1 for x in declared), len(declared)),
        point_instants=len(tri), observable=len(eligible),
        observable_rate=_ratio(len(eligible), len(tri)),
        matched_observable=solved if complete else None,
        matched_observable_rate=_ratio(solved, len(eligible)) if complete else None,
        coverage=[dict(metric=key, confidence=level, n=len(xs), covered=sum(xs),
                       fraction=sum(xs)/len(xs)) for (key, level), xs in sorted(coverage.items())])
    for key in ("position_error_m", "attitude_error_deg", "elapsed_ns"):
        summary[key] = _stats([v[key] for v in rows if v[key] is not None])
    return dict(summary=summary, rows=rows, observations=observations, returns=returns,
                targets=targets, triangulation=tri)
