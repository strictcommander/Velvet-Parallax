"""仿真公开包的只读接口。先让独立进程输出全部预测，再封存，最后才允许打开真值。"""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

SCHEMA = "flightlab.sim.v1"


def require(test, error):
    if not test:
        raise ValueError(error)


def unique(items):
    d = dict(items)
    require(len(d) == len(items), "JSON 出现重复键")
    return d


def invalid(token):
    raise ValueError("非有限 JSON 数 " + token)


def parse(text):
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def records(data):
    return [parse(line) for line in data.splitlines()]


def key(row):
    c, i = row["camera_id"], row["frame_id"]
    require(type(c) is str and re.fullmatch("[A-Za-z0-9_.-]+", c) and c not in {".", ".."}
            and type(i) is int and i >= 0, "非法相机或帧编号")
    return c, i


def public_manifest(path):
    require(path.is_dir() and path.resolve() == path.absolute(), "公开包必须为无链接的实际目录")
    allowed = {"calibration.json", "frames.jsonl"}
    for file in allowed:
        require((path/file).is_file() and not (path/file).is_symlink(), "缺少公开清单或标定")
    calibration = parse((path/"calibration.json").read_bytes())
    require(calibration["schema"] == SCHEMA, "标定格式不匹配")
    require(set(calibration)=={"schema","cameras"}, "标定清单存在未授权字段")
    fields = {"camera_id","width","height","K","dist","R_cw","t_cw_m","exposure_ns"}
    for cam in calibration["cameras"]:
        require(set(cam)==fields, "相机参数缺失或存在未授权字段")
        require(all(type(cam[name]) is int and cam[name]>0 for name in ("width","height")),
                "相机尺寸非法")
        require(type(cam["exposure_ns"]) is int and cam["exposure_ns"]>=0, "曝光时长非法")
    cams = {c["camera_id"]:c for c in calibration["cameras"]}
    require(cams and len(cams) == len(calibration["cameras"]), "空标定或重复相机")
    index = {}
    for row in records((path/"frames.jsonl").read_bytes()):
        require(set(row)=={"camera_id","frame_id","timestamp_ns","dropped","image"},
                "仅允许帧号、相机号、名义时刻、丢帧和图像路径")
        c, i = k = key(row)
        require(k not in index and c in cams and type(row["timestamp_ns"]) is int
                and type(row["dropped"]) is bool, "采集清单键或时间非法")
        expected = None if row["dropped"] else f"images/{c}/{i:06d}.png"
        require(row["image"] == expected, "公开图片命名或丢帧记录不匹配")
        if expected:
            allowed.add(expected)
        index[k] = row
    frames = {k[1] for k in index}
    require(frames and min(frames)==0 and max(frames)+1==len(frames)
            and len(index)==len(cams)*len(frames), "采集清单未覆盖所有相机和帧")
    found = set()
    for f in path.rglob("*"):
        require(not f.is_symlink() and (f.is_dir() or f.is_file()), "公开输入不允许链接或特殊文件")
        if f.is_file():
            found.add(f.relative_to(path).as_posix())
    require(found == allowed, f"公开清单有缺失或额外文件 {found ^ allowed}")
    return cams, index


def seal(data):
    """内核封存同一字节流，写入、增长和截断均禁止。"""
    fd = os.memfd_create("frozen-predictions", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    with os.fdopen(fd, "w+b", closefd=False) as stream:
        stream.write(data)
        stream.flush()
    bits = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL
    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, bits)
    require(fcntl.fcntl(fd, fcntl.F_GET_SEALS) & bits == bits, "预测封存失败")
    return fd


def runtime():
    """两阶段使用相同的系统运行库，单独挂载 GL 动态库的系统选择链接。"""
    venv = Path(sys.prefix)
    require(venv != Path(sys.base_prefix), "需要项目运行环境")
    gl = Path("/usr/lib/x86_64-linux-gnu/libGL.so.1")
    alias = gl.readlink()
    require(alias.parent == Path("/etc/alternatives") and gl.resolve().is_relative_to("/usr/lib"),
            "图形库不在项目约定的系统路径")
    return ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
            "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--symlink", str(gl.resolve(strict=True)), str(alias),
            "--ro-bind", str(venv), "/venv", "--dev", "/dev", "--proc", "/proc",
            "--tmpfs", "/tmp", "--chdir", "/tmp"]


def solve(public, solver, case, nthreads, index):
    """隔离任务的根目录只挂系统运行库、求解入口和公开包，关闭网络，不映射宿主进程。"""
    require(solver.is_file() and not solver.is_symlink(), "需指定已授权的独立求解入口")
    require(1 <= nthreads <= len(os.sched_getaffinity(0)), "并行数超出本次分配的空闲核")
    case.mkdir()
    argv = runtime() + ["--ro-bind", str(public), "/input", "--ro-bind", str(solver), "/solver.py"]
    for k, v in dict(PATH="/venv/bin:/usr/bin", HOME="/tmp", TZ="Asia/Shanghai",
                     LANG="C.UTF-8", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                     OPENCV_OPENCL_RUNTIME="disabled", NUMEXPR_NUM_THREADS="1",
                     MKL_NUM_THREADS="1", WORKERS=str(nthreads)).items():
        argv.extend(["--setenv", k, v])
    argv.extend(["/venv/bin/python", "-I", "-B", "/solver.py", "/input"])
    t0 = time.perf_counter_ns()
    with (case/"solver.log").open("xb") as log:
        result = subprocess.run(argv, stdout=subprocess.PIPE, stderr=log, check=True,
                                stdin=subprocess.DEVNULL, close_fds=True)
    elapsed = time.perf_counter_ns()-t0
    pred = records(result.stdout)
    seen = set()
    for row in pred:
        k = key(row)
        require(k in index and k not in seen and not index[k]["dropped"], "预测键不合法")
        require(type(row["timestamp_ns"]) is int and row["timestamp_ns"]==index[k]["timestamp_ns"],
                "预测时戳与采集清单不符")
        seen.add(k)
    fd = seal(result.stdout)
    dst = case/"predictions.jsonl"
    with dst.open("xb") as f:
        f.write(os.pread(fd, len(result.stdout), 0))
        f.flush()
        os.fsync(f.fileno())
    dst.chmod(0o400)
    require(dst.stat().st_size == len(result.stdout), "冻结长度不符")
    return dict(fd=fd, size=len(result.stdout), elapsed_ns=elapsed, frozen_ns=time.time_ns(),
                camera_frames=len(pred), threads=nthreads, solver=solver.name)


def frozen_rows(job):
    return records(os.pread(job["fd"], job["size"], 0))
