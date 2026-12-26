"""汇总已完成的独立试验，不重算预测，不移动原始记录。"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import os
from statistics import median
import time
import numpy as np

from experiments import save, now


def load(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def aggregate_ids(records):
    items = defaultdict(list)
    for row in records:
        if row["attempts"]:
            items[row["layout"],row["missing"],row["sigma_mm"]].append(row)
    counts = ("attempts","true_in_set","unique_correct","unique_wrong","ambiguous","no_match")
    return [dict(layout=k[0], lost=k[1], sigma_mm=k[2], masks=len(rows),
                 **{name:sum(row[name] for row in rows) for name in counts})
            for k,rows in sorted(items.items())]


def profile(scene):
    audit = load(scene/"audit.json")
    checks = audit["checks"]
    totals = defaultdict(list)
    reference = None
    summary = None
    for d in sorted(scene.glob("entry_*")):
        meta = load(d/"freeze.json")
        if meta["frozen_ns"]>audit["opened_ns"]:
            raise ValueError("真值访问早于结果封存")
        frozen = [json.loads(s) for s in (d/"predictions.jsonl").read_text().splitlines()]
        # 仅比较原始检测量，耗时与调度序号单列。不同算力若给出不同检测则明确中止汇总。
        data = [(r["camera_id"],r["frame_id"],r["timestamp_ns"],r["points"]) for r in frozen]
        report = load(d/"summary.json")
        if reference is None:
            reference = data
            summary = report
        if reference != data:
            raise ArithmeticError("并行与串行预测不一致")
        batches = {}
        for row in frozen:
            f = row["frame_id"]
            if f in batches and batches[f]!=row["batch_ns"]:
                raise ArithmeticError("同帧组时延不一致")
            batches[f]=row["batch_ns"]
        totals[meta["threads"]].append(dict(batch=list(batches.values()),elapsed=meta["elapsed_ns"],
                                              service=[r["elapsed_ns"] for r in frozen]))
    timings=[]
    for n,rows in sorted(totals.items()):
        ts = [v for row in rows for v in row["batch"]]
        service = [v for row in rows for v in row["service"]]
        ms = np.array(ts)/1e6
        timings.append(dict(workers=n, repeats=len(rows), batches=len(ts),
                            camera_images=len(service), batch_median_ms=median(ms),
                            batch_p95_ms=float(np.percentile(ms,95)),batch_max_ms=float(ms.max()),
                            camera_median_ms=median(service)/1e6,
                            camera_p95_ms=float(np.percentile(service,95))/1e6,
                            batch_fps=len(ts)*1e9/sum(ts), process_ms=median(r["elapsed"] for r in rows)/1e6,
                            all_camera_fps=len(service)*1e9/sum(r["elapsed"] for r in rows)))
    by_count = defaultdict(list)
    for item in audit["subsets"]:
        by_count[len(item["cameras"])].append(item)
    views = [dict(n=n, combinations=len(rows), points=rows[0]["total"],
                  worst=min(r["solved"] for r in rows), best=max(r["solved"] for r in rows))
             for n,rows in sorted(by_count.items())]
    detail = load(scene/"entry_00"/"all_records.json")
    errors = [o for o in detail["observations"] if o["physical_error_px"] is not None
              and o["status"]!="center_invisible" and o["physical_error_px"]>1.]
    single = [r["physical_error_px"] for r in detail["observations"]
              if r["physical_id"] is not None and not r["duplicate_hit"]
              and r["status"]!="center_invisible"]
    if len(single)!=summary["unique_physical_centers"]:
        raise ArithmeticError("恰有一个候选的真值点数量与按候选统计不符")
    summary.update(single_within_1px=sum(e<=1 for e in single),
                   multiple_centers=sum(t["visible"] and t["hits"]>1 for t in detail["targets"]),
                   single_error_px={"median":float(np.median(single)), "p95":float(np.percentile(single,95)),
                                    "max":float(max(single))} if single else None)
    return dict(checks={k:v for k,v in checks.items() if k not in {"details","clocks"}},
                delay_ns=[min(c["delta_ns"] for c in checks["clocks"]),
                          max(c["delta_ns"] for c in checks["clocks"])],
                frames=len(detail["rows"]), summary=summary, timing=timings, views=views,
                over_1px=len(errors), truth_opened_ns=audit["opened_ns"])


def consolidate(numeric, studies, measurement, output):
    output.mkdir()
    start = time.perf_counter()
    case = load(numeric/"cases.json")
    cross = load(studies/"additional.json")
    ids = aggregate_ids(load(studies/"coding.json"))
    a = numeric/"numeric"
    layout = load(a/"designs.json")
    coverage = load(a/"coverage.json")
    exposure = load(a/"blur.json")
    clocks = load(a/"clocks.json")
    gates = load(measurement/"benchmark"/"freeze.json")
    scenes = []
    for k,name in enumerate(gates["samples"]):
        scene = profile(measurement/"benchmark"/f"scene_{k:02d}")
        scene["source"] = name
        if gates["all_frozen_ns"]>scene["truth_opened_ns"]:
            raise ValueError("同批次存在提前读取真值的问题")
        scenes.append(scene)
    group = [{"key":k, "N":s["N"], "B":s["B"], "fraction":s["N_over_B"],
              "visible":s["truth_visible"],"meets":s["meets_95"]}
             for k,s in enumerate(cross["cohort"])]
    data = dict(created=now(), pid=os.getpid(), numeric=str(numeric), studies=str(studies),
                measurement=str(measurement), passed=case["result"]["passed"]+cross["passed"],
                failed=case["result"]["failed"]+cross["failed"], group=group,
                axes=load(a/"axes.json"), clocks={k:{f:v for f,v in r.items() if f!="residuals_us"}
                 for k,r in clocks["fits"].items()},
                stereo_count=len(clocks["stereo"]), layouts=len(layout["layouts"]),
                all_camera_sets=len(layout["cameras"]), picks=layout["picks"],
                best_cameras=layout["preferred"], baseline=layout["baselines"],
                coverage=coverage, ids=ids, faults=load(a/"fault.json"), blur_count=len(exposure),
                acceleration_max_px=max(abs(x["continuous_bias_px"]) for x in exposure),
                sampling_max_px={str(s):max(abs(x["sampling_bias_px"]) for x in exposure
                    if x["psf_sigma_px"]==s) for s in sorted({x["psf_sigma_px"] for x in exposure})},
                scenes=scenes, seconds=time.perf_counter()-start)
    save(output/"summary.json", data)
    print("通过",data["passed"],"失败",data["failed"])
    print("位置/姿态重复数",sum(v["trials"] for v in coverage.values()),
          "身份试验",sum(r["attempts"] for r in ids))
    for scene in scenes:
        print(scene["source"], scene["views"], scene["timing"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("numeric","studies","measurement","output"):
        cli.add_argument("--"+key, type=Path, required=True)
    consolidate(**vars(cli.parse_args()))
