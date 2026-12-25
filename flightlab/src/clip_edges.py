"""同一原图只读一次，用三个开源跟踪器的输出分别触发独立灰度测量。"""
from recording import *
from measure import fit
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import cv2
NAMES=['v7_CoTracker3','v7.1_BootsTAPIR','v7.2_TAPNext++']
def run():
    folders=[]
    for version in NAMES:
        info=json.loads((LAB/version/'当前运行.json').read_text())
        folder=Path(info['run_dir'])
        assert (folder/'pipeline_complete.json').exists()
        folders.append(folder)
    archives=[np.load(f/'raw.npz') for f in folders]
    keys=archives[0]['clips']
    assert all(np.array_equal(a['clips'],keys) for a in archives)
    net=np.stack([a['xy'] for a in archives])
    visible=np.stack([a['seen'] for a in archives])
    refined=np.full_like(net,np.nan)
    def apply(jt):
        j,t=jt
        c,i=keys[j]
        im=cv2.imread(str(files(CAMS[c],FRAMES[i+t])),0)
        begin=perf_counter()
        times=[]
        for a in range(len(NAMES)):
            start=perf_counter()
            for k in np.flatnonzero(visible[a,j,t]):
                uv=net[a,j,t,k]
                if (uv<0).any() or (uv>=[4096,3000]).any():continue
                r=fit(im,uv)
                if r is not None:refined[a,j,t,k]=r[:2]
            times.append(perf_counter()-start)
        return [int(c),int(i+t+FIRST),*times]
    with Session('v7.3','原图测量对比',len(keys)*16) as log:
        log.update(frame_skipping=True)
        with log.stage('recognition'):
            rows=[]
            with ThreadPoolExecutor(4) as pool:
                for row in pool.map(apply,itertools.product(range(len(keys)),range(16))):
                    rows.append(row)
                    log.status['completed_images']=len(rows)
                    if len(rows)%16==0:log.update(camera=CAMS[row[0]],frame=row[1])
            np.savez(log.out/'measured.npz',xy=refined,clips=keys)
        with log.stage('export'):
            ts,rel=ticks()
            outrows=[]
            for a,name in enumerate(NAMES):
                for j,(c,i) in enumerate(keys):
                    for l in range(16):
                        xy=refined[a,j,l]
                        for k in range(4):
                            ok=np.isfinite(xy[k]).all()
                            outrows.append([name,CAMS[c],i+FIRST+l,ts[i+l,c],rel[i+l,c],MARKS[k],bool(l==0),bool(ok),*(xy[k] if ok else ('',''))])
            table(log.out/(log.prefix+'_坐标明细.csv'),'version,camera,frame,timestamp,time_s,identity,query,identified,x_top,y_top'.split(','),outrows)
            table(log.art/'精测耗时.csv',['相机序号','帧号',*[n+'_秒' for n in NAMES]],rows)
        with log.stage('verification'):
            ref=legacy()
            r=np.stack([ref[i:i+16,c] for c,i in keys])
            r[:,0]=np.nan
            summary={}
            for a,name in enumerate(NAMES):
                er=np.linalg.norm(refined[a]-r,axis=-1)
                e=er[np.isfinite(er)]
                summary[name]=dict(n=int(len(e)),within_1=int((e<1).sum()),p95=float(np.percentile(e,95)),maximum=float(np.max(e)),median=float(np.median(e)))
            print(summary)
            save(log.out/'report.json',summary)
        print(summary,file=sys.__stdout__)
if __name__=='__main__':run()
