"""只在独立运行结束后比较同口径计数。与跟踪、标定和三维求解隔离。"""
from pathlib import Path
from datetime import datetime
import argparse
import json
import numpy as np
from catalogue import PLANS, PILOTS
from launch import WORK, ZONE
from reconstruction import summarize, table, save, now


def read(folder, labels, segment=None):
    path = folder.resolve(strict=True)
    if path != folder.absolute() or not path.is_relative_to(WORK):
        raise PermissionError('只比较本轮独立重放的真实目录')
    jobroot = path.parent if path.name in ('co','boots','next') else path
    cfg = json.loads((jobroot/'invocation.json').read_text(encoding='utf8'))
    version = cfg['plan']['name']
    if version not in PLANS or version == 'v11' or not cfg.get('raw_images'):
        raise ValueError('此处只比较历史版本的本次独立原图重放')
    status = json.loads((jobroot/'status.json').read_text(encoding='utf8'))
    if cfg.get('check') or status.get('version') != version:
        raise ValueError('独立任务版本或模式不符')
    if cfg.get('trial') or status.get('trial'):
        if (version!='v6' or cfg.get('trial') is not True or status.get('trial') is not True
                or status.get('model_name')!=cfg.get('model_name') or cfg.get('model_name') not in PILOTS
                or cfg.get('release') or status.get('mode')!='试跑'):
            raise ValueError('试跑记录与模型来源不一致')
    if 'stage' in status:
        finished = status['stage'] == 'complete'
    else:
        finished = status['complete'] is True and status['mode'] == '独立重建'
    if not finished:
        raise ValueError('独立流程没有完成')
    if cfg['manual']:
        raise ValueError('人工查询的物理身份须单独审核，不自动合并')
    with np.load(path/'measurements.npz', allow_pickle=False) as data:
        all_labels = data['identities'].tolist()
        ids = [all_labels.index(label) for label in labels]
        obs = data['obs'][:, :, ids]
        err = data['error_px'][:, :, ids]
        xyz = data['xyz'][:, ids]
        arrays = {k:data[k] for k in ('frames','cameras','timestamps','T','K','distortion')}
    if segment is not None:
        first, last = segment
        if not 135 <= first <= last <= 870:
            raise ValueError('飞机连续比较区间越界')
        if version in ('v7.4','v7.5'):
            raise ValueError('三标记与飞机的时钟和对象不同')
        use = (arrays['frames'] >= first) & (arrays['frames'] <= last)
        np.testing.assert_array_equal(arrays['frames'][use], np.arange(first, last+1))
        obs, err, xyz = obs[use], err[use], xyz[use]
        for key in ('frames','timestamps'):
            arrays[key] = arrays[key][use]
    count = int(np.isfinite(obs).all(-1).sum())
    method = version + ('/'+path.name if path != jobroot else '')
    if cfg.get('trial'):
        method += '/试跑/'+cfg['model_name']
    result = dict(method=method, path=str(path), slots=int(err.size),
                  observed=count, missing=int(err.size-count), xyz=int(np.isfinite(xyz).all(-1).sum()),
                  reprojection_px=summarize(err))
    definition = cfg['plan']['criteria']
    if cfg.get('trial'):
        definition = 'v6 原程序试跑，不作为正式验收'
    if version == 'v7.3':
        definition = '模型预测引导的光度定位，未独立验证物理身份'
    condition = (cfg['input'], definition)
    return condition, arrays, result


def compare(paths, labels, segment=None):
    if len(paths) < 2 or not labels or len(labels) != len(set(labels)):
        raise ValueError('需要多个独立重放目录与唯一的共同身份列表')
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError('同一运行不能计入两次')
    entries = [read(path, labels, segment) for path in paths]
    condition, baseline, _ = entries[0]
    reports = []
    for key, arrays, row in entries:
        if key != condition:
            raise ValueError('输入或统计定义不同')
        for name, values in arrays.items():
            np.testing.assert_array_equal(values, baseline[name], err_msg=f'{name} 不一致')
        reports.append(row)
    best = max(r['observed'] for r in reports)
    target = (95*best+99)//100
    for r in reports:
        r.update(best=best, minimum=target, ratio=r['observed']/best if best else None,
                 passed=r['observed'] >= target if best else None)
    return dict(completed=now(), labels=labels, input=condition[0], definition=condition[1],
                first=int(baseline['frames'][0]), last=int(baseline['frames'][-1]),
                method='同原图、帧、时间戳、身份和相机参数，按已识别的原始二维观测数计算。'
                       '三角化仅报告可解点的几何自洽偏差，无独立真值时不宣称识别误差。',
                rows=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--segment', type=int, nargs=2, metavar=('FIRST','LAST'),
                        help='所有输入均须完整覆盖同一个预先指定的连续区间')
    args = parser.parse_args()
    report = compare(args.runs, args.labels, args.segment)
    dest = WORK/datetime.now(ZONE).strftime('同口径对比_%Y%m%d_%H%M%S_%f')
    dest.mkdir()
    save(dest/'summary.json', report)
    rows = []
    for item in report['rows']:
        err = item['reprojection_px']
        rows.append([item[k] for k in ('method','slots','best','observed','missing','ratio','minimum','passed','xyz')]
                    + [err.get(k) for k in ('n','median','p95','maximum','rms')])
    fields = '版本 位置总数 同口径最优 当前 未识别 比例 最低要求 是否达95% 可解三维点 可重投影数 中位_px P95_px 最大_px 均方根_px'
    table(dest/'统计.csv', fields.split(), rows)
    print(dest)


if __name__ == '__main__':
    main()
