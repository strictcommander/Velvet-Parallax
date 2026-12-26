"""相邻帧双向唯一匹配。人工仅判读轨段所属的部位，不写入任何测量坐标。"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from common import write_csv, partition


def load_features(folder):
    return np.genfromtxt(Path(folder)/"features.csv", delimiter=",", skip_header=1, ndmin=2)


def reliable(a):
    return (a[:, 11] <= .105) & (a[:, 12] <= 1.3) & (a[:, 6] >= 14) & (a[:, 10] >= .90)


def segments(a):
    ok = reliable(a)
    traces = []
    for c in range(4):
        idx = np.flatnonzero((a[:, 0] == c) & ok)
        groups = {}
        for k in idx:
            groups.setdefault(int(a[k, 1]), []).append(k)
        prev = {}
        for t, current in sorted(groups.items()):
            mapping = {}
            if t-1 in groups:
                before = np.array(groups[t-1])
                one, two = a[before], a[current]
                dist = cdist(one[:, 3:5], two[:, 3:5])
                diam = cdist(np.log(one[:, 6:7]), np.log(two[:, 6:7]))
                ratio = cdist(np.log(one[:, 5:6]), np.log(two[:, 5:6]))
                cost = (dist/45)**2 + (diam/.27)**2 + (ratio/.60)**2
                for i, j in enumerate(cost.argmin(axis=1)):
                    if i == cost[:, j].argmin() and cost[i, j] <= 9:
                        mapping[current[j]] = prev[before[i]]
            for k in current:
                if k not in mapping:
                    mapping[k] = len(traces)
                    traces.append([])
                traces[mapping[k]].append(k)
            prev = mapping
    return [np.array(trace) for trace in traces]


def classify(a, traces, anchor_file):
    anchors = {}
    with Path(anchor_file).open(encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            key = tuple(int(row[k]) for k in ("c", "frame", "idx"))
            p = int(row["point"])-1
            if not 0 <= p < 4 or key in anchors:
                raise ValueError(row)
            anchors[key] = p
    chosen = {}
    used = set()
    for trace in traces:
        labels = set()
        for k in trace:
            key = tuple(a[k, :3].astype(int))
            if key in anchors:
                labels.add(anchors[key])
                used.add(key)
        if not labels:
            continue
        if len(labels) != 1:
            raise ValueError(f"同一轨段内身份不一致 {trace}")
        p = labels.pop()
        for k in trace:
            c, t, _ = a[k, :3].astype(int)
            if (c, t, p) in chosen:
                raise ValueError(f"同机同帧同点重复 {c} {t} {p}")
            chosen[c, t, p] = k
    if set(anchors) != used:
        raise ValueError(f"未命中的人工判读 {set(anchors)-used}")
    return chosen


def observations(a, chosen, nframes):
    obs = np.full((nframes, 4, 4, a.shape[1]), np.nan)
    for (c, t, p), k in chosen.items():
        obs[t, c, p] = a[k]
    return obs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("anchors", type=Path)
    args = parser.parse_args()
    a = load_features(args.folder)
    traces = segments(a)
    chosen = classify(a, traces, args.anchors)
    labels = {k: p+1 for (c, t, p), k in chosen.items()}
    seg = {k: n for n, trace in enumerate(traces) for k in trace}
    rows = ([int(c), int(t), int(i), partition(int(t)), seg.get(k, ""), labels.get(k, ""),
             "assigned" if k in labels else "unconfirmed" if k in seg else "profile_reject"]
            for k, (c, t, i) in enumerate(a[:, :3]))
    write_csv(args.folder/"identity.csv", ["c", "frame", "idx", "partition", "segment", "point", "status"], rows)


if __name__ == "__main__":
    main()
