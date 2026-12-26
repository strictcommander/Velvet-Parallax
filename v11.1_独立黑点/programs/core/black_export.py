"""导出暗斑实测、刚体假设和时间轴。无姿态时不填坐标和角度。"""
from pathlib import Path
from contextlib import contextmanager
import argparse
import csv
import json
import numpy as np
from scipy.spatial.transform import Rotation
from black_data import CAMERAS, FRAMES, ROOT, WORK, clock, holdout, checked, jsonable, report, stamp
from verify_geometry import evaluate

HERE = Path(__file__).resolve().parent


@contextmanager
def output(folder, name, columns):
    with (folder/name).open('x', encoding='utf-8-sig', newline='') as f:
        out = csv.writer(f)
        out.writerow(columns.split(','))
        def write(row):
            if len(row) != 1+columns.count(','):
                raise ValueError('记录列数与表头不符')
            out.writerow(jsonable(row))
        yield write


def angles(h):
    # 黑点右手基到世界右手基的旋转，R=Rz(偏航) Ry(俯仰) Rx(横滚)。
    # 俯仰到达正负九十度时，横滚和偏航不再能分别观测。
    r = h[:, :3]
    pitch = np.arctan2(-r[2, 0], np.hypot(r[2, 1], r[2, 2]))
    if np.hypot(r[2, 1], r[2, 2]) <= 1e-10:
        return [None, float(np.degrees(pitch)), None]
    roll = np.arctan2(r[2, 1], r[2, 2])
    yaw = np.arctan2(r[1, 0], r[0, 0])
    return np.degrees([roll, pitch, yaw]).tolist()


def render(folder, records):
    html = (HERE/'black_view.html').read_text(encoding='utf-8')
    code = (HERE/'black_view.js').read_text(encoding='utf-8')
    if html.count('__RECORDS__') != 1 or html.count('__PROGRAM__') != 1:
        raise ValueError('模板插槽有误')
    text = json.dumps(jsonable(records), ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    document = html.replace('__PROGRAM__', code).replace('__RECORDS__', text.replace('<', '\\u003c'))
    with (folder/'黑点轨迹回放.html').open('x', encoding='utf-8') as f:
        f.write(document)


def export(source, folder, *, scope, definition, unit, metric, timebase, input_root=ROOT/'input'):
    source = checked(source)
    folder = Path(folder).resolve()
    if not folder.is_relative_to(WORK.resolve()) or not np.isfinite(timebase) or timebase <= 0:
        raise ValueError('输出位置或时钟频率不正确')
    if scope not in ('development', 'frozen'):
        raise ValueError('需要指明时段用途')
    if not definition or not unit:
        raise ValueError('需要指明世界和结构坐标定义以及单位')
    with np.load(source, allow_pickle=False) as z:
        frames = z['frames']
        if scope == 'development' and holdout(frames).any():
            raise ValueError('开发报告不能使用留出帧')
        if scope == 'frozen' and not np.array_equal(frames, FRAMES):
            raise ValueError('最终回放必须保留全部帧')
        T, P, obs, body, pose = [z[k] for k in ('T', 'P', 'obs', 'body', 'pose')]
        reasons = z['reason'].tolist()
        keys = z['ids'].tolist()
        source_ids = z['associations']
        ambiguous = z['ambiguous']
        if not np.array_equal(z['cameras'], CAMERAS):
            raise ValueError('相机清单与冻结结果不一致')
    if (source_ids.shape != obs.shape[:-1] or ambiguous.shape != source_ids.shape
            or not np.array_equal(source_ids >= 0, np.isfinite(obs[..., 0]))
            or np.any(source_ids < -1) or ambiguous.dtype != bool):
        raise ValueError('每一条像素测量均需原始编号及争议标记')
    if len(reasons) != len(frames) or len(keys) != len(body) or len(set(keys)) != len(body):
        raise ValueError('身份或逐帧说明不完整')
    if not np.isfinite(body).all() or not all(isinstance(v, str) and v for v in reasons):
        raise ValueError('需提供有限黑点构型及各帧解算来源或失败原因')
    audit = evaluate(T, P, obs, body, pose, frames)
    solved = audit['poses']['emitted']
    if np.any(solved & (audit['poses']['status'] != 'locally_observable')):
        raise ValueError('输出位姿未通过必要的几何检查')
    if not np.array_equal(solved, np.isfinite(pose).all((1, 2))):
        raise ValueError('位姿数据不完整')
    folder.mkdir(parents=True, exist_ok=False)
    ticks = clock(input_root)[0]
    seconds = (ticks[:, 0] - ticks[0, 0]) / timebase
    direct = audit['direct']
    traced = audit['poses']['error_px']
    rows = []
    with output(folder, '黑点位姿.csv', '帧号,相对秒,留出,有解,状态,有效点,直接三维点,X,Y,Z,横滚_deg,俯仰_deg,偏航_deg,qx,qy,qz,qw,R11,R12,R13,R21,R22,R23,R31,R32,R33,几何状态,姿态条件数,争议观测数') as poses, \
         output(folder, '黑点坐标.csv', '帧号,身份,可见机数,三角测量状态,实测X,实测Y,实测Z,结构推算X,结构推算Y,结构推算Z') as positions, \
         output(folder, '各机像素.csv', '帧号,相机,原始时钟,身份,已测,x左上,y左上,三角重投影_px,刚体重投影_px,原始暗峰编号,身份争议,原图文件') as pixels:
        for i, f in enumerate(frames):
            u = obs[i]
            seen = np.isfinite(u[..., 0])
            xyz = direct['xyz'][i]
            tri = np.isfinite(xyz[:, 0])
            h = pose[i] if solved[i] else None
            sec = seconds[int(f)-135]
            euler = angles(h) if solved[i] else [None]*3
            parameters = [*h[:, 3], *euler, *Rotation.from_matrix(h[:, :3]).as_quat(),
                          *h[:, :3].ravel()] if solved[i] else [None]*19
            poses([f, sec, int(holdout(f)), int(solved[i]), reasons[i],
                   seen.sum(), tri.sum(), *parameters, audit['poses']['status'][i],
                   audit['poses']['condition'][i], int((ambiguous[i] & seen).sum())])
            model = body @ pose[i, :, :3].T + pose[i, :, 3]
            for k, name in enumerate(keys):
                positions([f, name, seen[:, k].sum(), direct['status'][i, k], *xyz[k], *model[k]])
                for c, cam in enumerate(CAMERAS):
                    pixels([f, cam, ticks[f-135, c], name, int(seen[c, k]), *u[c, k],
                            direct['error_px'][i, k, c], traced[i, c, k],
                            source_ids[i,c,k] if seen[c,k] else None, int(ambiguous[i,c,k]),
                            f'{cam}/frame_{int(f):06d}.bmp'])
            rows.append(dict(frame=f, t=sec, held=bool(holdout(f)), h=h, euler=euler,
                        reason=reasons[i], xyz=[[k,*xyz[k]] for k in np.flatnonzero(tri)],
                        uv=[[[k,*u[c,k],float(np.round(traced[i,c,k],4)),int(ambiguous[i,c,k]),
                             int(source_ids[i,c,k])] for k in np.flatnonzero(seen[c])] for c in range(len(CAMERAS))]))
    # 单机一行，点列表只含实测。空列表表示该时刻未获身份，完整缺失表仍在各机像素文件。
    with (folder/'评测观测.jsonl').open('x', encoding='utf-8') as fp:
        for i, f in enumerate(frames):
            for c, cam in enumerate(CAMERAS):
                points = [dict(point_id=keys[k], x=float(obs[i,c,k,0]), y=float(obs[i,c,k,1]),
                               raw_id=int(source_ids[i,c,k]), disputed=bool(ambiguous[i,c,k]))
                          for k in np.flatnonzero(source_ids[i,c]>=0)]
                item = dict(camera_id=cam,frame_id=int(f),timestamp_ns=int(ticks[int(f)-135,c]),
                            holdout=bool(holdout(f)), points=points)
                fp.write(json.dumps(item,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    with output(folder, '黑点三维构型.csv', '身份,结构x,结构y,结构z') as model_file:
        for name, p in zip(keys, body):
            model_file([name, *p])
    label = '完整时段' if scope == 'frozen' else '开发时段'
    title = f'{label}，{len(CAMERAS)} 机同步采集 {len(frames)} 组，{metric}'
    description = definition + '  旋转顺序为 ZYX，XYZ 表示黑点结构原点。'
    render(folder, dict(rows=rows, body=body, ids=keys, size=[4096,3000], cameras=CAMERAS,
                        scope=title, definition=description, unit=unit))
    sizes = {'黑点位姿.csv':len(frames), '黑点坐标.csv':len(frames)*len(keys),
             '各机像素.csv':len(CAMERAS)*len(frames)*len(keys), '黑点三维构型.csv':len(keys)}
    for name, size in sizes.items():
        with (folder/name).open(encoding='utf-8-sig', newline='') as fp:
            reader = csv.reader(fp)
            columns = len(next(reader))
            n = 0
            for record in reader:
                if len(record) != columns:
                    raise ValueError('导出列数不符')
                n += 1
            if n != size:
                raise ValueError('导出行数不符')
    report(folder/'export_complete.json', dict(source=source, version='v11.1', scope=scope,
           definition=description, unit=unit, clock_hz=timebase, completed=stamp(),
           solved=solved.sum(), tables=sizes, audit=audit['summary']))
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('folder')
    parser.add_argument('--input', dest='input_root', default=ROOT/'input', type=Path)
    parser.add_argument('--scope', required=True, choices=['development', 'frozen'])
    parser.add_argument('--definition', required=True)
    parser.add_argument('--unit', required=True)
    parser.add_argument('--metric', required=True)
    parser.add_argument('--timebase', type=float, required=True)
    print(export(**vars(parser.parse_args())))
