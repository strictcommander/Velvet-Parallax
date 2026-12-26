"""把结果表嵌入离线查看器。原始图像和结果均留在项目目录内。"""

import argparse
import json
from pathlib import Path

from common import CAMERAS, POINTS, SIZE
from figures import records, OVERLAY


def values(row, keys, digits=7):
    return [round(float(row[k]), digits) if row[k] else None for k in keys]


def build(result, template):
    summary = json.loads((result/"汇总.json").read_text(encoding="utf-8"))
    data = {"summary":summary,"cameras":CAMERAS,"names":POINTS,"size":SIZE,"colors":OVERLAY}
    frames=[]
    for j, row in enumerate(records(result/"同步帧概览.csv")):
        if int(row["frame"]) != j or not (result/"画面"/f"{j:06d}.jpg").is_file():
            raise ValueError("预览图与轨迹不匹配")
        frames.append({"t":round(float(row["time_s"]),9),"g":row["partition"],"n":int(row["valid_points"]),
                       "m":[],"v":[[] for _ in CAMERAS]})
    for row in records(result/"四点轨迹.csv"):
        m=frames[int(row["frame"])]["m"]
        if int(row["point"]) != len(m)+1:
            raise ValueError("点序不符")
        m.append({"s":row["state"],"n":int(row["n_views"]),
                  "xyz":values(row,("X_U","Y_U","Z_U")),
                  "d":values(row,("dX_U","dY_U","dZ_U","displacement_U")),
                  "e":values(row,("rms_px","peak_px"),5)})
    for row in records(result/"二维观测.csv"):
        if row["confirmed"] == "1":
            frame=frames[int(row["frame"])]
            frame["v"][int(row["c"])].append(
                [int(row["point"])-1,*values(row,("u_px","v_px","major_px","err_px"),4)])
    for f in frames:
        if len(f["m"])!=4 or sum(m["n"] for m in f["m"])!=sum(map(len,f["v"])):
            raise ValueError("二维与三维表数量不符")
    data["frames"]=frames
    prefix=template.read_text(encoding="utf-8")
    if prefix.count("__LOCAL_DATA__")!=1:
        raise ValueError("数据占位符不唯一")
    body=json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("</","<\\/")
    with (result/"逐帧查看.html").open("x",encoding="utf-8") as fp:
        fp.write(prefix.replace("__LOCAL_DATA__",body))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("result",type=Path)
    args=parser.parse_args()
    build(args.result,Path(__file__).with_name("viewer.html"))
