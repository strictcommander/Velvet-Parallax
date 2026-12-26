"""用两个不相交时段集的静态场景特征，核验独立 A306 相机对在本次采集中的适用程度。"""
from itertools import combinations
import argparse,time,json
import cv2,numpy as np
from calib_scene import CAMS,WORK,session,save,now,write_table,external,points,centers,update
from pathlib import Path

def skew(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])

def relative(T,i,j):
    R=T[j,:,:3]@T[i,:,:3].T
    return R,T[j,:,3]-R@T[i,:,3]

def sampson(T,P,i,j,src,dst):
    # 将两幅原图的去畸变导数代入极线距离的一阶近似，单位为两幅原图的合成像素偏差。
    R,t=relative(T,i,j)
    E=skew(t)@R
    def normalized(uv,p):
        w=points(uv,p)
        h=.001
        J=np.stack([(points(uv+v,p)-points(uv-v,p))/(2*h) for v in np.eye(2)*h],-1)
        return np.column_stack((w,np.ones(len(w)))),J
    a,G=normalized(src,P[i]);b,H=normalized(dst,P[j])
    ga=b@E;gb=a@E.T
    v=(ga*a).sum(1)
    u1=np.einsum('ni,nij->nj',ga[:,:2],G)
    u2=np.einsum('ni,nij->nj',gb[:,:2],H)
    return v/np.sqrt((u1*u1+u2*u2).sum(1))

def stats(d):
    a=np.asarray(d,dtype=float)
    if not np.isfinite(a).all():raise ValueError('统计时出现缺失值')
    if not len(a):return {'count':0}
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),
                max=float(np.max(a)),rms=float(np.sqrt((a*a).mean())),within1=int((a<=1).sum()),within5=int((a<=5).sum()))

# 相机成组标定依赖固定场景本身。下面只描述该场地的标定格、地面基座和胶带框。
# 区域为 4096×3000 原图左上零基的半开矩形。其他布置必须显式提供新场地的对应区域。
ZONES={
    'BC-PC01-C0':[[2260,440,2600,900],[1300,2350,2460,3000]],
    'BC-PC01-C1':[[2330,350,2710,805],[1320,2250,2660,3000]],
    'BC-PC08-C0':[[1270,325,1630,810],[930,2210,2170,3000]],
    'BC-PC08-C1':[[2110,300,2440,810],[1590,2180,2940,3000]]}

def prepare(scene,zones):
    if not (scene/'pipeline_complete.json').is_file() or not scene.resolve().is_relative_to(WORK.parents[2]):raise ValueError(scene)
    out=[]
    sift=cv2.SIFT.create(nfeatures=4000,contrastThreshold=.012,enable_precise_upscale=True)
    for i,cam in enumerate(CAMS):
        views=[]
        for mark in 'AB':
            im=cv2.imread(str(scene/(cam+'_'+mark+'.png')),0)
            if im is None or im.shape!=(3000,4096):raise ValueError('静态图像不完整')
            descriptors=[];uv=[]
            for left,top,right,bottom in zones[cam]:
                if not (0<=left<right<=4096 and 0<=top<bottom<=3000):raise ValueError('固定标定区越界')
                crop=im[top:bottom,left:right].copy()
                keys,f=sift.detectAndCompute(crop,None)
                if f is None:continue
                f=np.sqrt(f/np.linalg.norm(f,ord=1,axis=1,keepdims=True))
                descriptors.append(f)
                uv.extend([(k.pt[0]+left,k.pt[1]+top) for k in keys])
            if len(uv)<2:raise ValueError('指定固定标定区内缺少静态特征')
            views.append((np.asarray(uv),np.vstack(descriptors)))
        out.append(views)
    return out

def match(a,b):
    search=cv2.BFMatcher(cv2.NORM_L2)
    def directional(desc,other):
        best=search.knnMatch(desc,other,k=2)
        return {m.queryIdx:m.trainIdx for m,n in best if m.distance<.8*n.distance}
    ab=directional(a[1],b[1])
    ba=directional(b[1],a[1])
    return {i:j for i,j in ab.items() if ba.get(j)==i}

def evaluate(scene,out,camera_source,regions=None):
    T,P=external(camera_source)
    zones=ZONES if regions is None else json.loads(Path(regions).read_text(encoding='utf-8-sig'))
    if not set(CAMS).issubset(zones):raise ValueError('请用 --regions 提供每个机位的固定场地标定区')
    save(out/'configuration.json',dict(regions=zones,camera_source=str(camera_source.resolve(strict=True)),scene=str(scene.resolve(strict=True))))
    np.savez(out/'A306_external_only.npz',T=T,P=P,cameras=np.array(CAMS),source='独立拍摄 A306 外部标定原值，尚非本场景的最终标定')
    feat=prepare(scene,zones)
    static=[];names=[];rows=[];results={}
    for i,(a,b) in enumerate(feat):
        matched=match(a,b)
        # 在完全不相交的两组采集中，检查描述子和同机逐像素位置的一致性。
        valid={k:l for k,l in matched.items() if np.linalg.norm(a[0][k]-b[0][l])<=1.}
        static.append(valid)
        names.append([CAMS[i],len(a[0]),len(b[0]),len(matched),len(valid)])
    write_table(out/'固定特征.csv','相机,特征A,特征B,双向对应,同机1像素内',names)
    for i,j in combinations(range(len(CAMS)),2):
        t0=time.perf_counter()
        ma,mb=[match(feat[i][s],feat[j][s]) for s in range(2)]
        strong=[(k,l) for k,l in ma.items() if k in static[i] and l in static[j] and mb.get(static[i][k])==static[j][l]]
        rec=dict(matches_a=len(ma),matches_b=len(mb),cycle=len(strong),baseline_m=float(np.linalg.norm(centers(T)[i]-centers(T)[j])))
        if strong:
            x=np.array([feat[i][0][0][k] for k,l in strong]);y=np.array([feat[j][0][0][l] for k,l in strong])
            r=sampson(T,P,i,j,x,y)
            rec['source_epipolar']=stats(abs(r))
            for idx,(k,l) in enumerate(strong):
                xa=feat[i][1][0][static[i][k]];yb=feat[j][1][0][static[j][l]]
                rows.append([i,j,k,l,*x[idx],*y[idx],*xa,*yb,r[idx]])
        results[str(i)+'_'+str(j)]=rec
        update(out/'阶段日志.jsonl',dict(pair=[i,j],ended=now(),seconds=time.perf_counter()-t0,**rec))
        print(i,j,rec,flush=True)
    save(out/'外部标定固定点核验.json',results)
    write_table(out/'静态四环.csv','相机1,相机2,索引1,索引2,x1,y1,x2,y2,复测x1,复测y1,复测x2,复测y2,外部极线偏差_px',rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',type=Path)
    parser.add_argument('--camera-source',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--regions',type=Path)
    q=parser.parse_args()
    with session('外部标定固定点核验',q.output) as out:evaluate(q.scene,out,q.camera_source,q.regions)
