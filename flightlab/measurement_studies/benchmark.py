"""封存后评测。每个场景所有程序完成匹配并封存以后，独立评测进程才可访问真值。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from blind import public_manifest, solve, frozen_rows, require, parse, runtime

HERE = Path(__file__).resolve().parent


def save(path, data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    with path.open("x", encoding="utf-8") as stream:
        stream.write(raw + "\n")


def judge(truth, cameras, index, jobs, case, identity):
    require(truth.is_dir() and truth.resolve()==truth.absolute(), "真值目录不可为链接")
    payload = dict(identity=identity, cameras=cameras, index=list(index.values()),
                   jobs=[dict(frozen_ns=j["frozen_ns"], predictions=frozen_rows(j)) for j in jobs])
    args = runtime() + ["--ro-bind", str(truth), "/truth"]
    for name in ("judge.py","evaluation.py","geometry.py","blind.py"):
        args += ["--ro-bind", str(HERE/name), "/analysis/"+name]
    for name in ("scipy", "scipy.libs"):
        args += ["--ro-bind", str(HERE.parent/"lib"/name), "/deps/"+name]
    for k,v in dict(PATH="/venv/bin:/usr/bin", HOME="/tmp", TZ="Asia/Shanghai",
                    LANG="C.UTF-8", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                    OPENCV_OPENCL_RUNTIME="disabled", MKL_NUM_THREADS="1",
                    PYTHONNOUSERSITE="1", PYTHONPATH="/analysis:/deps").items():
        args.extend(["--setenv", k, v])
    args += ["/venv/bin/python", "-B", "/analysis/judge.py"]
    with (case/"judge.log").open("xb") as log:
        result = subprocess.run(args, stdout=subprocess.PIPE, stderr=log, check=True,
                                input=json.dumps(payload,allow_nan=False).encode())
    return parse(result.stdout)


def timing(pred, ns):
    batches = {r["frame_id"]:r["batch_ns"] for r in pred if "batch_ns" in r}
    service = [r["elapsed_ns"] for r in pred if "elapsed_ns" in r]
    def stats(xs):
        if not xs:
            return None
        ms = np.array(list(xs))/1e6
        return dict(n=len(ms), median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),
                    max_ms=float(ms.max()))
    return dict(service=stats(service), batch=stats(batches.values()), total_ms=ns/1e6,
                pipeline_camera_fps=len(pred)*1e9/ns,
                batch_fps=len(batches)*1e9/sum(batches.values()) if batches else None)


def run_scenes(scenes, output, programs, identity=False, repeats=1):
    require(repeats>=1 and (repeats==1 or not identity), "计时重复只对匿名探针开放")
    sequence = [e for i in range(repeats) for e in (programs if i%2==0 else programs[::-1])]
    output.mkdir()
    storage = []
    print("PID",os.getpid(),"CPU",sorted(os.sched_getaffinity(0)),flush=True)
    try:
        for idx, source in enumerate(scenes):
            case = output / f"scene_{idx:02d}"
            case.mkdir()
            public = source/"public"
            cams, index = public_manifest(public)
            jobs = []
            storage.append((source,case,cams,index,jobs))
            for j,(program,threads) in enumerate(sequence):
                job = solve(public,program,case/f"entry_{j:02d}",threads,index)
                jobs.append(job)
                job["timing"] = timing(frozen_rows(job), job["elapsed_ns"])
                meta = {k:v for k,v in job.items() if k!="fd"}
                save(case/f"entry_{j:02d}"/"freeze.json", meta)
                print("已封存", idx, j, job["camera_frames"], job["threads"], flush=True)
        # 防止一个场景的评分被用于调整同批次的其他场景。
        gate = time.time_ns()
        save(output/"freeze.json", dict(all_frozen_ns=gate, identity=identity, samples=[str(p) for p in scenes],
                                         programs=[dict(path=str(p),workers=w) for p,w in sequence]))
        for source,case,cams,index,jobs in storage:
            evaluated = judge(source/"truth", cams, index, jobs, case, identity)
            require(evaluated["opened_ns"]>=gate, "真值访问时序错误")
            save(case/"audit.json", {k:v for k,v in evaluated.items() if k!="reports"})
            for i,report in enumerate(evaluated["reports"]):
                dest=case/f"entry_{i:02d}"
                save(dest/"all_records.json", report)
                save(dest/"summary.json", report["summary"])
            s = evaluated["reports"][0]["summary"]
            audit = evaluated["checks"]
            print(case.name, {k:audit[k] for k in ("poses","targets","projected","world_max_m",
                  "opencv_difference_px","projection_max_px","public_calibration_agrees")})
            print({k:s[k] for k in ("truth_visible","predictions","unique_physical_centers",
                  "missed","status_counts","physical_error_px","physical_fraction_within_1px",
                  "N","B","N_over_B","meets_95","observable","point_instants")})
    finally:
        for _,_,_,_,jobs in storage:
            for j in jobs:
                os.close(j["fd"])


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", action="append", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--solver", action="append", type=Path, required=True)
    cli.add_argument("--workers", type=int, nargs="+", default=[1])
    cli.add_argument("--identity", action="store_true", help="仅在已独立标定物理身份时启用")
    cli.add_argument("--repeat", type=int, default=1)
    opt=cli.parse_args()
    run_scenes([p.absolute() for p in opt.source], opt.output,
               [(p.absolute(),w) for p in opt.solver for w in opt.workers], opt.identity, opt.repeat)
