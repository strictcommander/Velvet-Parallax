"""在新建隔离目录中分两次调用同一历史版本。外层负责互斥、挂载和资源监测。"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter, time_ns
import json
import os
import subprocess
import sys

from catalogue import AIR, BASE
from phased_proof import Session, FRAMES, N, check, identity, read


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='microseconds')


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False)


def scan(s, initial, begin):
    # 必须先加载本版环境。尤其 v4 系禁止抢先加载另一套 OpenCV。
    os.environ.update(CUDA_VISIBLE_DEVICES='', OPENCV_OPENCL_RUNTIME='disabled',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1', OPENCV_FOR_THREADS_NUM='1')
    save(s.started, initial)
    sources = s.sources()
    sys.path.insert(0, str(s.code))
    if s.v4:
        import scan_v4 as module
    else:
        import scan_sequence as module
    from input_isolation import install_input_isolation
    from pipeline import clock
    check(Path(module.__file__).parent == s.code, '扫描入口不属于本版')
    audit = install_input_isolation(s.root, s.scan/'scan_input_audit.json')
    clock(s.root, FRAMES)
    start = perf_counter()
    config, summary = module.scan(s.root, s.scan, s.workers)
    elapsed = perf_counter() - start
    saved = read(s.scan/'configuration.json')
    check(saved == json.loads(json.dumps(config)) and saved['detector'] == json.loads(json.dumps(
          module.detector_v4.CONFIG if s.v4 else module.CONFIG)), '扫描存档与本次配置不一致')
    if s.v4:
        check(saved['environment'] == module.runtime_environment.VERSIONS
              and saved['identity'] == json.loads(json.dumps(module.identity_geometry.CONFIG)),
              '图像依赖或身份参数不符')
        if s.ver == 'v4.2':
            check(saved['opencv_rng_seed_per_image'] == module.FRAME_RANDOM_SEED, '逐图随机种子不符')
    result = s.inspect_scan(sources, False)
    check(result['summary'] == json.loads(json.dumps(summary)) and s.sources() == sources
          and identity(s.invocation) == initial['invocation'] and not audit.denied,
          '原始输入发生变化、计数不符或扫描越权')
    proof = dict(initial, status='complete', completed=now(), completed_ns=time_ns(),
                 sources=sources, scan=result, audit=audit.snapshot(), scan_seconds=elapsed,
                 stage_seconds=perf_counter()-begin, gpu_devices=[],
                 scope=('本版逐图开启记录及父进程 Python 审计' if s.v4 else
                        '父进程 Python 审计及全量枚举，不能覆盖 OpenCV 原生读盘调用'))
    save(s.proof, proof)
    return dict(images=summary['images'], scan_seconds=elapsed, stage_seconds=proof['stage_seconds'])


def finish(s, initial, begin):
    save(s.out/'finish_started.json', initial)
    proof = s.verify_scan()
    check(proof['completed_ns'] <= initial['started_ns'], '扫描尚未完成')
    count = s.field()
    from pipeline import clock, unpack, export
    from field_calibration import current
    import cv2
    cv2.setNumThreads(1)
    stamps = clock(s.root, FRAMES)
    t0 = perf_counter()
    calib = current(BASE/'field_input', s.job['camera_source'], s.job['landmarks'], s.out)
    check(tuple(calib.cameras) == AIR and all(size == (4096, 3000) for size in calib.size),
          '现场标定与原图不符')
    t1 = perf_counter()
    args = [sys.executable, '-Bu', str(BASE/s.plan.source), '--input-root', str(s.root),
            '--workers', str(s.workers)]
    if s.v4:
        args += ['--run-dir', str(s.run)]
    else:
        args += ['--name', s.run.name]
        if s.external:
            args += ['--scan-dir', str(s.scan)]
    subprocess.run(args, check=True)
    t2 = perf_counter()
    rows, native = s.native_rows(proof['scan']['summary'])
    obs, reason = unpack(rows, FRAMES, s.plan.identities)
    check(s.verify_scan() == proof and s.field() == count, '接续期间输入或扫描发生改变')
    t3 = perf_counter()
    stats = export(s.out, calib, FRAMES, stamps, s.plan.identities, obs, reason)
    check(stats['observed'] == native['identified'] and stats['slots'] == N, '导出与逐图识别计数不符')
    end = perf_counter()
    record = dict(initial, status='complete', completed=now(), completed_ns=time_ns(),
                  scan_proof_file=identity(s.proof), scan_reused=native['scan_reused'],
                  old_results_used=native['old_results_used'], command=args, native=native,
                  calibration_images=count, measurement_images=N, unique_images=N,
                  scan_seconds=proof['scan_seconds'], scan_stage_seconds=proof['stage_seconds'],
                  between_stages_seconds=(initial['started_ns']-proof['completed_ns'])/1e9,
                  field_seconds=t1-t0, tracking_seconds=t2-t1, export_seconds=end-t3,
                  finish_stage_seconds=end-begin, measurements=stats,
                  timing='本次分阶段运行。两阶段空档单列，阶段耗时含审计，不作为独占速度。')
    save(s.out/'finish_proof.json', record)
    return dict(scan_reused=native['scan_reused'], identified=native['identified'],
                xyz_solved=stats['xyz_solved'], stage_seconds=record['finish_stage_seconds'])


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ('scan', 'finish'):
        raise SystemExit('用法 phased_native.py scan|finish <本次独立目录>')
    phase = sys.argv[1]
    begin = perf_counter()
    started = time_ns()
    s = Session(Path(sys.argv[2]))
    s.before(phase == 'finish')
    initial = dict(phase=phase, version=s.ver, out=str(s.out), started=now(), started_ns=started,
                   invocation=s.invocation_id, workers=s.workers, scan_leaf=str(s.scan))
    result = (scan if phase == 'scan' else finish)(s, initial, begin)
    print(json.dumps(dict(phase=phase, status='complete', **result), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
