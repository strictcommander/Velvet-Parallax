"""v11 预注册采集核验。只读各机 frames.csv，不导入识别、相机或历史参考。"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from itertools import combinations
from time import perf_counter
import csv
import json
import math
import sys
from black_data import CAMERAS

BASE = Path(__file__).resolve().parents[2]
FRAMES = tuple(range(135, 871))
BLOCK = 16
TZ = timezone(timedelta(hours=8))


def now():
    return datetime.now(TZ).isoformat(timespec='microseconds')


def split(frame):
    if frame not in range(FRAMES[0], FRAMES[-1]+1):
        raise ValueError('帧号越界')
    block = (frame-FRAMES[0])//BLOCK
    return block, 'holdout' if block % 5 == 2 else 'development'


def save(path, result):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, allow_nan=False, ensure_ascii=False, indent=2)


def table(path, fields, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            if len(row) != len(fields):
                raise ValueError('表头与记录列数不符')
            writer.writerow(row)


def usage():
    fields = dict(row.split(': ') for row in Path('/proc/self/io').read_text().splitlines())
    return {k:int(fields[k]) for k in ('read_bytes', 'rchar')}


def camera_ticks(camera):
    # 本阶段只验证清单。真实曝光、帧内容和黑点是否可见不能由清单直接确定。
    index = {}
    path = BASE/'input'/camera/'frames.csv'
    before = usage()
    start = perf_counter()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['index','timestamp','file']:
            raise ValueError(f'{camera} 采集清单表头异常')
        for row in reader:
            f = int(row['index'])
            if not FRAMES[0] <= f <= FRAMES[-1]:
                continue
            if f in index or row['file'] != f'frame_{f:06d}.bmp':
                raise ValueError(f'{camera} 帧号重复或文件名不符 {f}')
            index[f] = int(row['timestamp'])
    seconds = perf_counter()-start
    after = usage()
    if tuple(index) != FRAMES:
        raise ValueError(f'{camera} 缺帧或顺序异常')
    diff = [index[b]-index[a] for a,b in zip(FRAMES,FRAMES[1:])]
    if min(diff) <= 0:
        raise ValueError(f'{camera} 时钟非严格递增')
    result = dict(file=str(path.relative_to(BASE)), rows=len(index), interval_min=min(diff),
                  interval_median=median(diff), interval_max=max(diff), duration=index[FRAMES[-1]]-index[FRAMES[0]],
                  list_bytes=path.stat().st_size, read_seconds=seconds,
                  io_delta={k:after[k]-before[k] for k in after})
    return index, result


def distribution(values):
    ordered = sorted(values)
    t = .95*(len(ordered)-1)
    j = math.floor(t)
    p95 = ordered[j]+(t-j)*(ordered[math.ceil(t)]-ordered[j])
    return dict(count=len(ordered), median=median(ordered), p95=p95, maximum=ordered[-1])


def main():
    t0 = perf_counter()
    stamp = datetime.now(TZ)
    out = BASE/'flightlab'/'work'/'black11'/'speed'/stamp.strftime('v11_采集核验_%Y%m%d_%H%M%S_%f')
    out.mkdir()
    print(out)
    ticks, reports = {}, {}
    for cam in CAMERAS:
        ticks[cam], reports[cam] = camera_ticks(cam)
    rel = {c:{f:ticks[c][f]-ticks[c][FRAMES[0]] for f in FRAMES} for c in CAMERAS}
    blocks, records, spread, logs = [], [], {}, []
    previous = None
    segment = -1
    for start in range(0,len(FRAMES),BLOCK):
        batch = FRAMES[start:start+BLOCK]
        i, role = split(batch[0])
        if role != previous:
            segment += 1
            previous = role
        blocks.append((i,batch[0],batch[-1],len(batch),i%5,role,segment))
        for f in batch:
            offsets = [rel[c][f] for c in CAMERAS]
            spread[f] = max(offsets)-min(offsets)
            records.append([f,i,i%5,role,segment,spread[f],*[ticks[c][f] for c in CAMERAS],*offsets])
            logs.append([f,now(),len(records),len(CAMERAS)*len(records),perf_counter()-t0])
    holdout = [f for f in FRAMES if split(f)[1] == 'holdout']
    if len(holdout) != 144 or len(FRAMES) != 736 or len(blocks) != 46:
        raise ValueError('分段与预注册不一致')
    period = min(v['interval_min'] for v in reports.values())
    # 任意两机同帧的相对时差小于半个最小帧间隔，保证相对时间轴上的最近邻唯一。
    if 2*max(spread.values()) >= period:
        raise ValueError('无法由相对时钟唯一判定同步帧号')
    pairs = []
    for c,d in combinations(CAMERAS,2):
        delta = [rel[c][f]-rel[d][f] for f in FRAMES]
        stats = distribution(list(map(abs,delta)))
        pairs.append([c,d,ticks[c][FRAMES[0]]-ticks[d][FRAMES[0]],min(delta),max(delta),
                      stats['median'],stats['p95'],stats['maximum']])
    table(out/'segments.csv',['block','first','last','frames','fold','split','segment'],blocks)
    header = ['frame','block','fold','split','segment','relative_spread_ticks',
              *(f'{c}_tick' for c in CAMERAS),*(f'{c}_relative' for c in CAMERAS)]
    table(out/'frames.csv',header,records)
    table(out/'pair_clock.csv',['camera_a','camera_b','start_offset','min_signed_drift','max_signed_drift',
          'median_abs_drift','p95_abs_drift','max_abs_drift'],pairs)
    table(out/'progress.csv',['frame','checked_at_beijing','groups','records','elapsed_seconds'],logs)
    hold = set(holdout)
    split_sizes = {'development':len(FRAMES)-len(hold),'holdout':len(hold)}
    rows = [[c,','.join(d for d in CAMERAS if d != c),role,n,(len(CAMERAS)-1)*n,n]
            for c in CAMERAS for role,n in split_sizes.items()]
    table(out/'held_camera.csv',['excluded','remaining','split','groups','input_records','held_records'],rows)
    # 从导出表逐行复查，防止训练方误把未连续的开发区间连为相邻帧。
    with (out/'frames.csv').open(encoding='utf-8-sig') as file:
        for f,row in zip(FRAMES,csv.DictReader(file),strict=True):
            if f != int(row['frame']) or int(row['block']) != (f-135)//16:
                raise ValueError('导出帧号或段号错误')
            if (row['split']=='holdout') != (32 <= (f-135)%80 < 48):
                raise ValueError('导出留段错误')
            for c in CAMERAS:
                if int(row[c+'_tick']) != ticks[c][f] or int(row[c+'_relative']) != rel[c][f]:
                    raise ValueError('导出时刻错误')
    results = dict(version='v11_采集核验',started=stamp.isoformat(),completed=now(),total_seconds=perf_counter()-t0,
                   groups=len(FRAMES),records=len(records)*len(CAMERAS),cameras=reports,blocks=len(blocks),
                   incomplete_blocks=[b[0] for b in blocks if b[3]!=BLOCK],splits=split_sizes,
                   holdout_ranges=[[b[1],b[2]] for b in blocks if b[5]=='holdout'],
                   all_spread_ticks=distribution(list(spread.values())),
                   development_spread_ticks=distribution([v for f,v in spread.items() if f not in hold]),
                   holdout_spread_ticks=distribution([spread[f] for f in hold]),
                   maximum_fraction_of_shortest_period=max(spread.values())/period,
                   held_predictions_possible_by_clock=len(CAMERAS)*len(FRAMES) if len(CAMERAS)>=3 else 0, camera_count=len(CAMERAS), observable_points=None, observable_poses=None,
                   note='各机按首帧独立归零。清单内无时钟频率和曝光偏置，时间量均为原始计数。缺少黑点和相机独立标定，无法仅据此判断几何可观测性。')
    save(out/'summary.json',results)
    print(json.dumps(results,ensure_ascii=False))


if __name__ == '__main__':
    main()
