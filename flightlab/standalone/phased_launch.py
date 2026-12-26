"""从空目录独立重放本版。扫描与计算可分时，无跨版本数据传递。"""
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import argparse
import json
import os
import subprocess
import time

from catalogue import AIR, BASE, PLANS
from launch import WORK, SOURCE, PYTHON, ZONE, Sandbox, command, disk, now, save
from phased_proof import PARTS, check, read, identity

VERSIONS = ('v2.1', 'v3', 'v3.1', 'v4', 'v4.1', 'v4.2')
CAL = BASE/'Calibration'/'independent'


def options(workers):
    return SimpleNamespace(input=BASE/'input', first=135, last=870, workers=workers,
                           cameras=[], camera_source=CAL/'cameras_raw4096.json',
                           landmarks=CAL/'station_landmarks.json', current_cameras=None, regions=None)


def root_for(version):
    check(version in VERSIONS, '不支持分阶段重放的版本')
    return WORK/(version+'_独立重建')/'results'


class Stage(Sandbox):
    def __init__(self, output, finish):
        super().__init__(output, allow_devices=finish)
        self.finish = finish
        self.environment = 'environment_finish' if finish else 'environment_scan'

    def native_stage(self):
        if not self.finish:
            return super().native_stage()
        stage = self.output/'native'
        for p in (stage, stage/'results', stage/'tmp'):
            check(p == p.resolve(strict=True) and p.is_dir(), '本次版本根被重定向')
        return stage

    def protect(self, version):
        """同时保护本次输出和虚拟版本根下可见的两条路径。"""
        for file in ('phased_native.py', 'phased_proof.py'):
            self.attach(SOURCE/file)
        for name in (('invocation.json', 'scan_started.json', 'scan_proof.json', 'scan_status.json') if self.finish else ('invocation.json',)):
            self.attach(self.output/name)
        if not self.finish:
            return
        area = 'results' if version.startswith('v4') else 'tmp'
        stem = f'frame_000135-frame_000870_{version}_'
        scan = Path(area)/(stem+'本次扫描')
        run = Path(area)/(stem+'独立重建')
        src = self.output/'native'/scan
        check(src.resolve(strict=True) == src and not (self.output/'native'/run).exists(),
              '没有本次扫描或发现其他已启动记录')
        for view in (self.output/'native', BASE/version):
            self.attach(src, view/scan)
            if version not in ('v3','v3.1'):
                for part in sorted(PARTS):
                    self.attach(src/part, view/run/part)

    def arguments(self, version, a, started):
        plan = PLANS[version]
        original, total = command(plan, a, self.output, self)
        check(total == 2944 and len(AIR) == 4, '原始图像数量错误')
        check(original[-4:] == [str(PYTHON), '-Bu', str(SOURCE/'pipeline.py'), str(self.output)], '标准启动器接口变化')
        canonical = self.manifest.copy()
        job = dict(plan=plan.record(), raw_images=total, mounts=canonical, phased=True, input=str(a.input),
                   camera_source=str(a.camera_source), first=a.first, last=a.last, workers=a.workers,
                   landmarks=str(a.landmarks), current_cameras=None, manual=False, cameras=[],
                   release=None, regions=None, reference_camera=None, started=started)
        path = self.output/'invocation.json'
        if not self.finish:
            save(path, job)
        else:
            check(read(path) == json.loads(json.dumps(job)), '本版实验的输入、挂载或参数发生变化')
        self.protect(version)
        tag = 'finish' if self.finish else 'scan'
        devices = [self.command[i+1] for i,x in enumerate(self.command) if x == '--dev-bind']
        expected = ['/dev/nvidia'+s for s in ('0','ctl','-uvm','-uvm-tools')] if self.finish else []
        check(devices == expected, '阶段显卡设备异常')
        if not self.finish:
            self.command.extend(['--setenv','BLACK_GPU_JOB','0','--setenv','CUDA_VISIBLE_DEVICES','',
                                 '--setenv','OPENCV_OPENCL_RUNTIME','disabled'])
        save(self.output/(tag+'_mounts.json'),dict(version=version, phase=tag, devices=devices,
            raw_images=total, canonical_count=len(canonical), mounts=self.manifest))
        return [*self.command, str(PYTHON), '-Bu', str(SOURCE/'phased_native.py'), tag, str(self.output)]


def run_stage(version, out, workers, started, finish):
    stamp = now()
    t0 = time.perf_counter()
    tag = 'finish' if finish else 'scan'
    record = dict(version=version, phase=tag, started=stamp, workers=workers, stage='starting')
    begin = disk()
    try:
        box = Stage(out, finish)
        args = box.arguments(version, options(workers), started)
        check(len(args) < 9000, '实际参数数目过多')
        subprocess.run(args, check=True)
        proof = read(out/(tag+'_proof.json'))
        check(proof['status']=='complete' and proof['version']==version and proof['out']==str(out),
              '阶段证据不完整')
        record.update(stage='complete')
    except BaseException as exc:
        record.update(stage='failed', error=str(exc)[:1200])
        raise
    finally:
        record.update(finished=now(), wall_seconds=time.perf_counter()-t0,
                      io_bytes={k:v-begin[k] for k,v in disk().items()})
        save(out/(tag+'_status.json'), record)
    return record

def scan_new(version, workers):
    """只能从空输出创建一次。会话只记录本次目录及文件身份，不能指定其他版本的扫描。"""
    check(2 <= workers <= 6, '阶段扫描同时使用二至六个工作进程')
    base = root_for(version)
    check(base.resolve() == base, '拒绝输出目录重定向')
    prefix = f'frame_000135-frame_000870_{version}_独立重建_'
    stamp = datetime.now(ZONE).strftime('%Y%m%d_%H%M%S_%f')
    out = base/(prefix+stamp)
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    started = now()
    run_stage(version, out, workers, started, False)
    return dict(version=version, out=str(out), workers=workers, started=started,
                files={p: identity(out/p) for p in ('invocation.json','scan_started.json','scan_status.json',
                       'scan_proof.json','scan_mounts.json')})


def finish_current(ticket):
    check(os.environ.get('BLACK_GPU_JOB') == '1', '须在有显卡许可的统一队列中运行')
    version, out = ticket['version'], Path(ticket['out'])
    check(out.parent == root_for(version) and out == out.resolve(strict=True) and
          out.name.startswith(f'frame_000135-frame_000870_{version}_独立重建_'), '本次目录信息不匹配')
    names = {'invocation.json','scan_started.json','scan_status.json','scan_proof.json','scan_mounts.json'}
    check(set(ticket['files']) == names and all(identity(out/p) == ticket['files'][p] for p in names),
          '本次扫描记录不符')
    prior = read(out/'scan_status.json')
    check(prior['stage'] == 'complete' and prior['phase'] == 'scan' and prior['version'] == version and
          prior['workers'] == ticket['workers'] and not (out/'status.json').exists(), '扫描中断或任务已结束')
    first = ticket['started']
    status = dict(version=version, started=first, phased=True, stage='starting')
    try:
        current = run_stage(version, out, ticket['workers'], first, True)
        elapsed = prior['wall_seconds']+current['wall_seconds']
        gap = (datetime.fromisoformat(current['started'])-datetime.fromisoformat(prior['finished'])).total_seconds()
        check(gap>=0, '阶段执行时钟倒置')
        status.update(stage='complete', wall_seconds=elapsed, gap_seconds=gap,
                      total_elapsed_seconds=(datetime.now(ZONE)-datetime.fromisoformat(first)).total_seconds(),
                      io_bytes={k:v+prior['io_bytes'][k] for k,v in current['io_bytes'].items()},
                      timing='扫描和接续的两段实际运行时间相加。间隔单列，共享资源时不代表独占性能。')
    except BaseException as exc:
        status.update(stage='failed', error=str(exc)[:1200])
        raise
    finally:
        status.update(finished=now())
        save(out/'status.json', status)
    print(json.dumps(status,ensure_ascii=False),flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('version',choices=VERSIONS)
    p.add_argument('--workers',type=int,default=4,choices=range(2,7))
    args = p.parse_args()
    check(os.environ.get('BLACK_GPU_JOB')=='1', '需先取得显卡许可')
    finish_current(scan_new(args.version,args.workers))


if __name__=='__main__':
    main()
