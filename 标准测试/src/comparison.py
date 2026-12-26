"""盲测交接和核对。新方法只提交未定尺的非负距离，无法测量的题也要占一行。"""

import argparse
import csv
from pathlib import Path

import numpy as np

from common import partition, write_csv, write_json


def read(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def assignments(root):
    rows = []
    for item in read(root/"主翼定尺"/"主翼定尺.csv"):
        t = int(item["frame"])
        if partition(t) != "scale":
            raise ValueError("主翼定尺混入其他帧")
        if item["used"] == "1":
            rows.append([f"scale_{t:06d}","scale",t,1,t,2])
    for q in read(root/"盲测题目"/"题目.csv"):
        a,b = int(q["from_frame"]), int(q["to_frame"])
        if partition(a) != "blind" or partition(b) != "blind":
            raise ValueError("盲测混入其他帧")
        rows.append([q["task"],q["quantity"],a,int(q["from_point"]),b,int(q["to_point"])])
    return rows


def prepare(root):
    rows = assignments(root)
    write_csv(root/"盲测题目"/"提交模板.csv",
              ["task","quantity","from_frame","from_point","to_frame","to_point","valid","estimate"],
              ([*r,None,None] for r in rows))
    coords = {(int(r["frame"]), int(r["point"])):r for r in read(root/"四点轨迹.csv")}
    def xyz(t,p):
        r = coords[t,p]
        if r["valid"]!="1":
            raise ValueError("定尺样本无有效坐标")
        return np.array([float(r[k+"_U"]) for k in "XYZ"])
    anchors = []
    for _, kind, t, p, _, q in rows:
        if kind == "scale":
            a,b = xyz(t,p), xyz(t,q)
            anchors.append([t,int(530<=t<=539),*a,*b,np.linalg.norm(a-b)])
    write_csv(root/"主翼定尺"/"基准线段.csv", ["frame","example","P1_X_U","P1_Y_U","P1_Z_U",
              "P2_X_U","P2_Y_U","P2_Z_U","length_U"], anchors)
    write_csv(root/"实测待补.csv", ["用途","端点或动作","量具名称","分辨率","单位","测量日期","机翼状态",
              "重复读数1","重复读数2","重复读数3","标定证书标准不确定度","读数来源","备注"], [
                ["设定物理尺度","1 主翼右至 2 主翼左白圆心的空间直线距离",*([""]*10),"与拍摄同一架飞机、同一贴片"],
                ["封存独立核验","3 尾翼右至 4 尾翼左白圆心的空间直线距离",*([""]*10),"单独保管，不能参与定尺"],
                ["独立位移核验（若有）","同一点由起始位到终止位的标准位移",*([""]*10),"另记对应同步帧号及运动方向"]
              ])


def summarize(rows, kind):
    part = [r for r in rows if r[1]==kind]
    diffs = np.array([r[-2] for r in part if r[-2] is not None])
    return {"questions":len(part),"reference_valid":sum(r[2] for r in part),
            "prediction_valid":sum(r[3] for r in part),"comparable":len(diffs),
            "mean_abs_U":float(np.abs(diffs).mean()) if len(diffs) else None,
            "rms_U":float(np.sqrt(np.mean(diffs**2))) if len(diffs) else None,
            "max_abs_U":float(np.abs(diffs).max()) if len(diffs) else None}


def score(root, submission, out):
    keys = assignments(root)
    manifest = {r[0]:r for r in keys}
    if len(keys) != len(manifest):
        raise ValueError("题号重复")
    pred = {}
    for r in read(submission):
        task = r["task"]
        key = [task,r["quantity"],*[int(r[k]) for k in ("from_frame","from_point","to_frame","to_point")]]
        if task in pred or manifest.get(task)!=key or r["valid"] not in ("0","1"):
            raise ValueError(f"题号、状态或行内容有误 {task}")
        v = float(r["estimate"]) if r["estimate"] else None
        if (r["valid"]=="1")!=(v is not None) or (v is not None and (not np.isfinite(v) or v<0)):
            raise ValueError(f"有效值必须是非负有限数，失败值必须留空 {task}")
        pred[task]=v
    if set(pred)!=set(manifest):
        raise ValueError("缺少题号或存在多余题号")
    sample = [pred[t] for t,g,*_ in keys if g=="scale" and pred[t] is not None]
    if not sample or min(sample)<=0:
        raise ValueError("没有可用定尺量或存在零定尺读数")
    factor = 1./float(np.median(sample))
    # 到这里比例已固定，以下才接触盲测参考量。
    folder = root/"盲测答案_单独保管"
    targets = {}
    for file,k in [("尾翼距离.csv","length_U"), ("尾翼位移.csv","displacement_U")]:
        for row in read(folder/file):
            targets[row["task"]] = float(row[k]) if row["valid"]=="1" else None
    results = []
    for task,kind,*_ in keys:
        if kind=="scale":
            continue
        ref = targets[task]
        val = pred[task]*factor if pred[task] is not None else None
        diff = val-ref if ref is not None and val is not None else None
        results.append([task,kind,int(ref is not None),int(val is not None),ref,val,diff,
                        abs(diff) if diff is not None else None])
    out.mkdir(exist_ok=False,parents=True)
    write_csv(out/"比较.csv", ["task","quantity","reference_valid","submitted_valid","reference_U",
              "submitted_U","difference_U","abs_difference_U"], results)
    write_json(out/"统计.json", {"scale_used":len(sample),"factor_to_U":factor,
               "distance":summarize(results,"distance"), "displacement":summarize(results,"displacement"),
               "note":"只比较双方均有效的记录。差值相对于独立传统测量结果，未取得物理真值。" })


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("prepare")
    p.add_argument("root",type=Path)
    p=sub.add_parser("score")
    for name in ("root","submission","out"):
        p.add_argument(name,type=Path)
    a=parser.parse_args()
    if a.command=="prepare":
        prepare(a.root)
    else:
        score(a.root,a.submission,a.out)
