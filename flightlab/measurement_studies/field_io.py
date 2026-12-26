"""实拍黑点封存结果的只读核对与分母检查。输出始终放在新的评估目录。"""
from pathlib import Path
import csv
import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    def native(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(str(type(x)))
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, default=native, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text+"\n")


def rows(path, headers=True):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if headers:
            next(reader)
        yield from reader


def table(path, names, content):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(names)
        w.writerows(content)


def summary(x):
    a = np.asarray(x)
    require(np.isfinite(a).all(), "统计前须明确分离缺项")
    if not a.size:
        return dict(n=0,median=None,p95=None,maximum=None,rms=None)
    q = np.percentile(a, [50,95,100])
    return dict(n=a.size,median=q[0],p95=q[1],maximum=q[2],rms=np.sqrt(np.mean(a*a)))


def rate(n, d):
    return float(n/d) if d else None


def metric(error, scope):
    n = int(scope.sum())
    ok = scope & np.isfinite(error)
    x = error[ok]
    m = int((x<=1).sum())
    return dict(expected=n, missing=n-len(x), within=m, over=len(x)-m,
                within_paired=rate(m,len(x)), within_expected=rate(m,n), **summary(x))


def pixels(X, T, p):
    """由独立的复数畸变方程投影到原始像素，另用 OpenCV 检查。"""
    q = X @ T[:,:3].T + T[:,3]
    good = np.isfinite(q).all(axis=-1) & (q[...,2]>0)
    out = np.full((*X.shape[:-1],2), np.nan)
    x = q[good]
    if not len(x):
        return out
    f,g,cx,cy,k1,k2,p1,p2,k3 = p
    z = (x[:,0]+1j*x[:,1])/x[:,2]
    r = abs(z)**2
    t = p2+1j*p1
    uv = z*(1+r*(k1+r*(k2+r*k3))) + t*r + 2*z*(z*t.conjugate()).real
    out[good] = np.column_stack((f*uv.real+cx,g*uv.imag+cy))
    check = cv2.projectPoints(np.ascontiguousarray(X[good]),cv2.Rodrigues(T[:,:3])[0],T[:,3],
                              np.array([[f,0,cx],[0,g,cy],[0,0,1.]]),p[4:])[0].reshape(-1,2)
    require(np.allclose(out[good],check,atol=1e-7,rtol=1e-11),"投影公式交叉检查不一致")
    return out


def project(z, point=None):
    if point is None:
        point=z["body"] @ z["pose"][:,:,:3].transpose(0,2,1)+z["pose"][:,None,:,3]
    return np.stack([pixels(point,t,p) for t,p in zip(z["T"],z["P"])],axis=1)


def distance(x,y):
    return np.linalg.norm(x-y,axis=-1)


def arrays(file):
    with np.load(file,allow_pickle=False) as src:
        return {k:src[k] for k in src.files}


def checks(z, frames, cams):
    a, xy, pose = z["ids"],z["obs"],z["pose"]
    mask = a>=0
    ok = np.isfinite(pose).all(axis=(1,2))
    require(np.array_equal(z["frames"],frames) and list(z["cameras"])==list(cams),"帧或机位顺序不同")
    require((a>=-1).all() and np.isfinite(xy[mask]).all() and np.isnan(xy[~mask]).all(),
            "编号和空观测不一致")
    require(np.isnan(pose[~ok]).all(),"存在不完整位姿")
    require(not mask[:,[j for j in range(4) if j not in cams]].any(),"留出机位仍有参与观测")
    require(len(np.unique(a[mask]))==mask.sum(),"同一结果中重复使用原峰")
    axes = pose[ok,:,:3]
    require(np.max(abs(axes@axes.transpose(0,2,1)-np.eye(3)))<1e-8 and
            np.min(np.linalg.det(axes))>0, "位姿旋转矩阵无效")
    return ok


def load_input(root):
    seal=read(root/"封存.json")
    protocol=read(root/"黑点模型/参数与评估规则.json")
    # 两个独立封存沿用同一份导出约定，分别核对版本与参数，禁止用一个目录的协议评另一个目录。
    version=seal["version"]
    require(version in ("v11","v11.1") and protocol["version"]==version
            and protocol==seal["protocol"],"封存版本或协议不同")
    s = protocol["settings"]
    frames = np.arange(s["first_frame"],s["last_frame"]+1)
    held = ((frames-135)//16)%5==2
    require(len(frames)==736 and frames[0]==135 and len(s["cameras"])==4 and
            np.array_equal(frames[held],s["holdout"]) and np.array_equal(frames[~held],protocol["development"])
            and held.sum()==144 and s["timebase_hz"]==1e9, "划分不符合封存规则")
    base=root/"纯黑点成果"
    group=root/"分组测量"
    w=arrays(base/"全段世界坐标.npz")
    c=read(base/"相机与坐标.json")
    m=arrays(group/"main/逐帧观测.npz")
    ok=checks(m,frames,range(4))
    require(list(w["cameras"])==c["names"]==s["cameras"] and
            np.array_equal(w["frames"],frames) and np.array_equal(held,w["holdout"])
            and np.array_equal(w["solved"],ok), "坐标包与封存清单不同")
    for k in ("T","P"):
        require(np.array_equal(c[k],w[k]),"相机参数在导出中发生变化")
    for k,v in (("associations","ids"), ("obs","obs"), ("ambiguous","ambiguous")):
        require(np.array_equal(w[k],m[v],equal_nan=True),f"世界变换改动了 {k}")
    require(np.array_equal(w["ids"],[f"K{i+1:04d}" for i in range(len(w["body"]))]), "构型编号并非顺序排列")
    return seal,w,m,{"all":np.ones(len(frames),bool),"development":~held,"holdout":held}


def check_json(file,w):
    camera={k:i for i,k in enumerate(w["cameras"])}
    labels={k:i for i,k in enumerate(w["ids"])}
    seen=np.zeros((len(w["frames"]),4),bool)
    stamp=np.zeros(seen.shape,np.int64)
    ids=np.full_like(w["associations"],-1)
    xy=np.full_like(w["obs"],np.nan)
    dispute=np.zeros_like(w["ambiguous"])
    with file.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row=json.loads(line)
            i=row["frame_id"]-int(w["frames"][0])
            j=camera[row["camera_id"]]
            require(0<=i<len(seen) and not seen[i,j] and row["holdout"]==w["holdout"][i],"清单分组或行号重复")
            seen[i,j]=True
            stamp[i,j]=row["timestamp_ns"]
            for p in row["points"]:
                k=labels[p["point_id"]]
                require(ids[i,j,k]==-1 and p["raw_id"]>=0,"同机同帧重复编号或非法峰")
                ids[i,j,k]=p["raw_id"]
                xy[i,j,k]=p["x"],p["y"]
                dispute[i,j,k]=p["disputed"]
    valid=ids>=0
    require(seen.all() and np.array_equal(ids,w["associations"]) and np.array_equal(xy,w["obs"],equal_nan=True)
            and np.array_equal(dispute[valid],w["ambiguous"][valid]), "JSONL 与世界坐标包不同")
    return stamp


def check_csv(folder,w,stamp,rigid):
    """核实所有导出行，不用导出时的重投影残差替代独立计算。"""
    n,c,p=w["associations"].shape
    labels={k:i for i,k in enumerate(w["ids"])}
    cams={k:i for i,k in enumerate(w["cameras"])}
    base=int(w["frames"][0])
    shape=rows(folder/"黑点三维构型.csv")
    points=np.full_like(w["body"],np.nan)
    for row in shape:
        i=labels[row[0]]
        require(np.isnan(points[i]).all(),"重复构型点")
        points[i]=row[1:4]
    require(np.allclose(points,w["body"],atol=1e-12,rtol=0),"构型不一致")
    pose=np.full_like(w["pose"],np.nan)
    seen=set()
    counts=np.zeros((n,3),int)
    seconds=np.zeros(n)
    for v in rows(folder/"黑点位姿.csv"):
        i=int(v[0])-base
        require(0<=i<n and i not in seen and int(v[2])==w["holdout"][i]
                and int(v[3])==w["solved"][i],"位姿表索引或状态不符")
        seen.add(i)
        seconds[i]=float(v[1])
        counts[i]=[int(v[5]),int(v[6]),int(v[-1])]
        if int(v[3]):
            pose[i,:,:3]=np.array(v[17:26],float).reshape(3,3)
            pose[i,:,3]=v[7:10]
            for test in [Rotation.from_quat(np.array(v[13:17],float)),
                         Rotation.from_euler("xyz",np.array(v[10:13],float),degrees=True)]:
                require(np.max(np.abs(test.as_matrix()-pose[i,:,:3]))<1e-9,"欧拉角或四元数与旋转矩阵不一致")
    require(len(seen)==n and np.allclose(pose,w["pose"],equal_nan=True,atol=1e-12,rtol=0),"位姿表与坐标包不同")
    ids=w["associations"]
    valid=ids>=0
    multi=valid.sum(axis=1)
    predicted=w["body"]@pose[:,:,:3].transpose(0,2,1)+pose[:,None,:,3]
    found=np.zeros((n,p),bool)
    tri=np.full((n,p,3),np.nan)
    model=np.full_like(tri,np.nan)
    status={}
    for row in rows(folder/"黑点坐标.csv"):
        i,k=int(row[0])-base,labels[row[1]]
        require(0<=i<n and not found[i,k] and int(row[2])==multi[i,k],"坐标表机数、帧号或编号重复")
        found[i,k]=True
        status[row[3]]=status.get(row[3],0)+1
        if row[3]=="ok":
            require(multi[i,k]>=2,"单机不应计直接交会")
            tri[i,k]=row[4:7]
        else:
            require(not any(row[4:7]),"失败交会仍报直接三维")
        if any(row[7:10]):
            model[i,k]=row[7:10]
    require(found.all() and np.allclose(model,predicted,rtol=0,atol=1e-11,equal_nan=True),"结构推算与位姿不符")
    mask=np.isfinite(tri).all(axis=2)
    require(np.array_equal(counts[:,:2],np.stack([valid.sum((1,2)),mask.sum(1)],axis=1)),"逐帧测量数或交会数不符")
    e_tri=distance(project(w,tri),w["obs"])
    used=np.zeros_like(valid)
    raw=np.full_like(ids,-1)
    xy=np.full_like(w["obs"],np.nan)
    errors=np.full_like(xy,np.nan)
    disputed=np.zeros_like(valid)
    for row in rows(folder/"各机像素.csv"):
        i,j,k=int(row[0])-base,cams[row[1]],labels[row[3]]
        require(0<=i<n and not used[i,j,k] and int(row[2])==stamp[i,j] and
                int(row[4])==valid[i,j,k] and row[-1]==f"{row[1]}/frame_{row[0]:0>6s}.bmp",
                "像素索引、文件名、时刻、重复记录或状态不一致")
        used[i,j,k]=True
        disputed[i,j,k]=int(row[10])
        if row[4]=="1":
            xy[i,j,k]=row[5:7]
            raw[i,j,k]=int(row[9])
            if row[7]:
                errors[i,j,k,0]=float(row[7])
            if row[8]:
                errors[i,j,k,1]=float(row[8])
        else:
            require(not any(row[5:10]),"空槽位含伪测量")
    require(used.all() and np.array_equal(raw,ids) and np.array_equal(xy,w["obs"],equal_nan=True)
            and np.array_equal(disputed[valid],w["ambiguous"][valid]), "原峰、像素坐标或争议标签不符")
    diff=[]
    for i,a in enumerate((e_tri,rigid)):
        require(np.allclose(errors[...,i],a,atol=1e-7,rtol=0,equal_nan=True),"重投影不一致")
        diff.append(float(np.nanmax(abs(errors[...,i]-a))))
    return tri, e_tri, dict(status=status, rows_pixels=int(used.sum()),rows_xyz=int(found.sum()),
                   max_delta_px=diff, disputed_slot_delta=int((disputed!=w["ambiguous"]).sum()),
                   pose_dispute_count=int(counts[:,2].sum()),
                   elapsed_capture_s=seconds[-1],timestamp_span_s=(stamp[-1]-stamp[0])/1e9,
                   min_step_ns=np.diff(stamp,axis=0).min(0),max_step_ns=np.diff(stamp,axis=0).max(0),
                   clock_spread_ns=summary(np.ptp(stamp,axis=1).astype(float)))
