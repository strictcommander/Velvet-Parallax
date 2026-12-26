"""只核验同一隔离会话内的原生扫描和接续，不改变单段重放的审计。"""
import json
import os
import stat
from pathlib import Path

from catalogue import AIR, BASE, LAB, PLANS
from field_frames import exposures

FRAMES = list(range(135, 871))
N = 4 * len(FRAMES)
PARTS = {'configuration.json', 'scan_complete.json', 'detections'}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def readonly(path):
    check(os.statvfs(path).f_flag & os.ST_RDONLY, f'挂载不是只读 {path}')


def identity(path, *, frozen=False):
    s = path.lstat()
    check(stat.S_ISREG(s.st_mode) and path.resolve(strict=True) == path, f'文件异常 {path}')
    if frozen:
        readonly(path)
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def exact(folder, expected):
    check(folder.resolve(strict=True) == folder and {p.name for p in folder.iterdir()} == set(expected),
          f'目录内容或位置不符 {folder}')


class Session:
    def __init__(self, out):
        check(out.is_absolute() and out.is_relative_to(LAB/'work') and out.resolve(strict=True) == out,
              '必须使用本次绝对工作目录')
        self.out = out
        self.invocation = out/'invocation.json'
        self.invocation_id = identity(self.invocation)
        j = self.job = read(self.invocation)
        self.ver = j['plan']['name']
        check(self.ver in ('v2.1', 'v3', 'v3.1', 'v4', 'v4.1', 'v4.2'), '版本不支持原生接续')
        self.plan = PLANS[self.ver]
        self.v4 = self.ver.startswith('v4')
        self.external = self.ver in ('v3', 'v3.1')
        self.root = BASE/'input'
        self.task = BASE/self.ver
        self.code = self.task/'programs'
        self.workers = j['workers']
        check(j['phased'] is True and j['plan'] == json.loads(json.dumps(self.plan.record()))
              and (j['first'], j['last'], j['raw_images']) == (135, 870, N)
              and j['input'] == str(self.root) and type(self.workers) is int and 2 <= self.workers <= 6
              and not any(j.get(k) for k in ('manual', 'current_cameras', 'trial', 'release', 'cameras', 'regions'))
              and len(AIR) == 4 and tuple(sorted(set(AIR))) == AIR, '必须为本版四机全段独立自动运行')
        self.cal = [Path(j[k]) for k in ('camera_source', 'landmarks')]
        check(all(p.is_relative_to(BASE/'Calibration') for p in self.cal)
              and [p.name for p in self.cal] == ['cameras_raw4096.json', 'station_landmarks.json'],
              '仅接受独立原始标定及现场固定标注')
        check(self.task.samefile(out/'native') and self.task.resolve() == self.task
              and (out/'native').resolve() == out/'native', '虚拟版本目录与本次输出不一致')
        check(not any(p != self.task for p in BASE.glob('v[0-9]*')), '沙盒不应看见其他版本')
        self.parent = self.task/('results' if self.v4 else 'tmp')
        stem = f'frame_{FRAMES[0]:06d}-frame_{FRAMES[-1]:06d}_{self.ver}'
        self.scan = self.parent/(stem+'_本次扫描')
        self.run = self.parent/(stem+'_独立重建')
        self.started = out/'scan_started.json'
        self.proof = out/'scan_proof.json'

    def before(self, finish):
        exact(self.task/('tmp' if self.v4 else 'results'), [])
        check(not any((self.out/name).exists() for name in
                      ('field', 'measurements.npz', 'measurements.json', '逐点跟踪.csv', '逐点三维.csv',
                       'finish_started.json', 'finish_proof.json')), '发现先前重建记录')
        if not finish:
            exact(self.parent, [])
            check(not self.started.exists() and not self.proof.exists(), '禁止重复扫描')
            check(not list(Path('/dev').glob('nvidia*')), '扫描沙盒必须移除显卡设备')
            return
        exact(self.parent, [self.scan.name] if self.external else [self.scan.name, self.run.name])
        readonly(self.invocation)
        identity(self.proof, frozen=True)
        check(Path('/dev/nvidiactl').exists() and any(Path('/dev').glob('nvidia[0-9]*')), '接续缺少显卡设备')
        if not self.external:
            exact(self.run, PARTS)
        self.projection()

    def projection(self):
        original = self.out/'native'/self.scan.relative_to(self.task)
        check(original.samefile(self.scan), '扫描源目录不是本次提交的原叶')
        readonly(original)
        readonly(self.scan)
        if not self.external:
            for part in PARTS:
                src, dst = self.scan/part, self.run/part
                check(dst.resolve(strict=True) == dst and src.samefile(dst), f'接续投影不符 {dst}')
                readonly(dst)

    def sources(self):
        exact(self.root, AIR)
        files = [*self.cal, *sorted(self.code.glob('*.py'))]
        files.extend(LAB/'standalone'/(s+'.py') for s in (
            'phased_native', 'phased_proof', 'catalogue', 'pipeline', 'field_calibration',
            'field_frames', 'reconstruction'))
        check(BASE/self.plan.source in files, '未挂入本版原生程序')
        names = ['frames.csv', *(f'frame_{f:06d}.bmp' for f in FRAMES)]
        for cam in AIR:
            exact(self.root/cam, names)
            files.extend(self.root/cam/n for n in names)
        records = {str(p): identity(p, frozen=True) for p in files}
        check(len({tuple(records[str(self.root/c/n)][:2]) for c in AIR for n in names[1:]}) == N,
              '存在多个原图名指向同一文件')
        return records

    def field(self):
        names = [f'frame_{f:06d}.bmp' for f in exposures()]
        root = BASE/'field_input'
        exact(root, AIR)
        for cam in AIR:
            exact(root/cam, names)
            for n in names:
                p = root/cam/n
                check(p.samefile(self.root/cam/n) and p.resolve(strict=True) == p, '现场曝光与原图不一致')
                readonly(p)
        return len(names)*len(AIR)

    def inspect_scan(self, records, frozen):
        """逐帧检查来源及计数。用实际文件对象和时间核对两次挂载，保留原生扫描配置。"""
        exact(self.scan, PARTS)
        expected = {f'{c}_{f:06d}.json': (c, f) for c in AIR for f in FRAMES}
        exact(self.scan/'detections', expected)
        start = identity(self.started)
        end = identity(self.proof)[3] if frozen else None
        files = {}
        for item in ['configuration.json', 'scan_complete.json', *('detections/'+k for k in expected)]:
            sig = identity(self.scan/item, frozen=frozen)
            check(sig[3] >= start[3] and (end is None or sig[3] <= end), '扫描文件超出本阶段时段 '+item)
            files[item] = sig
        check(len({tuple(v[:2]) for v in files.values()}) == N+2, '重复使用扫描文件')
        cfg, result = read(self.scan/'configuration.json'), read(self.scan/'scan_complete.json')
        inventory = {f'{c}/frame_{f:06d}.bmp': records[str(self.root/c/f'frame_{f:06d}.bmp')][2:4]
                     for c in AIR for f in FRAMES}
        detector = self.code/('detector_v4.py' if self.v4 else 'marker_detector.py')
        check(cfg['input_root'] == str(self.root) and cfg['input_inventory'] == inventory
              and cfg['frames'] == FRAMES and cfg['cameras'] == list(AIR)
              and cfg['manual_seed'] is None and cfg['workers'] == self.workers
              and cfg['detector_source'] == detector.read_text(encoding='utf-8'), '扫描配置、原图或检测器不符')
        if self.v4:
            check(cfg['version'] == self.ver and cfg['prior_result_input'] is False
                  and cfg['identity_source'] == (self.code/'identity_geometry.py').read_text(encoding='utf-8')
                  and cfg['scan_source'] == (self.code/'scan_v4.py').read_text(encoding='utf-8')
                  and result['denied_access_count'] == 0, '本版身份算法、扫描程序或权限审计不符')
        seeds = dict.fromkeys(AIR, 0)
        total = 0
        for name, (c, f) in expected.items():
            row = read(self.scan/'detections'/name)
            check((row['camera'], row['frame'], row['source']) == (c, f, str(self.root/c/f'frame_{f:06d}.bmp'))
                  and isinstance(row['markers'], list) and type(row['identity']['ok']) is bool,
                  '原生检测来源或状态不符 '+name)
            if self.v4:
                audit = row['input_audit']
                check(audit['source_opened'] is True and audit['denied'] == [], '扫描读取审计失败 '+name)
            total += len(row['markers'])
            seeds[c] += int(row['identity']['ok'])
        check(result['status'] == 'complete' and result['images'] == N and result['identity_seeds'] == seeds
              and result['wall_seconds'] > 0 and (not self.v4 or result['candidates'] == total), '扫描汇总与逐帧不符')
        return dict(started_file=start, files=files, summary=result, candidates=total)

    def verify_scan(self):
        proof = read(self.proof)
        started = read(self.started)
        check(started['phase'] == 'scan' and started['scan_leaf'] == str(self.scan)
              and started['workers'] == self.workers and proof['gpu_devices'] == []
              and proof['completed_ns'] > started['started_ns']
              and all(proof[k] == value for k, value in started.items()), '首阶段启动记录与扫描证据不符')
        check(proof['status'] == 'complete' and proof['version'] == self.ver
              and proof['out'] == str(self.out) and proof['invocation'] == self.invocation_id == identity(self.invocation)
              and proof['sources'] == self.sources() and proof['audit']['denied'] == []
              and proof['scan'] == self.inspect_scan(proof['sources'], True), '本次扫描证据不完整或已被改动')
        self.projection()
        return proof

    def native_rows(self, summary):
        data = read(self.run/'observations.json')
        if self.v4:
            rows, meta = data, read(self.run/'metadata.json')
            check(meta['version'] == self.ver and meta['scan_root'] == str(self.run), '原生版本或扫描目录不符')
        else:
            rows, meta = data['observations'], data['metadata']
        if self.external:
            check(meta['scan_root'] == str(self.scan)
                  and read(self.run/'scan_complete.json') == dict(summary, reused_from=str(self.scan))
                  and read(self.run/'configuration.json') == read(self.scan/'configuration.json'), '原程序读取了其他扫描')
        done = read(self.run/('recognition_complete.json' if self.v4 else 'complete.json'))
        audit = read(self.run/'input_audit.json')
        check(meta['scan_reused'] is True and meta['scan'] == summary and meta['old_results_used'] is False
              and meta['manual_seed'] is None and meta['input_root'] == audit['input_root'] == str(self.root)
              and meta['frames'] == FRAMES and meta['cameras'] == list(AIR) and audit['denied'] == []
              and done['status'] == 'complete' and done['observations'] == len(rows) == N
              and done['identified'] == sum(row['identified'] for row in rows), '原生接续、审计或总数不符')
        return rows, dict(scan_reused=meta['scan_reused'], old_results_used=meta['old_results_used'],
                          gpu=meta['gpu'], observations=len(rows), identified=done['identified'],
                          denied=audit['denied'], wall_seconds=done['wall_seconds'])
