"""三种图案的单次首帧查询。记录窗口的计算用时与连续视频的采集时间。"""
from recording import *
import torch
from cotracker.predictor import CoTrackerOnlinePredictor
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
VENDOR=one('单点跟踪/预训练对比_*')
LABELS=['棋盘角点','圆环中心','灰度散斑']
def data():
    paths=sorted((ROOT/'单点跟踪').glob('Pic_*.bmp'))
    ids=np.array([int(f.stem.split('-')[1]) for f in paths])
    meta=json.loads((VENDOR/'init.json').read_text())
    assert paths[0].name==meta['first'] and np.array_equal(ids,np.arange(414,2433))
    dates=[datetime.strptime(f.name[4:21],'%Y%m%d%H%M%S%f') for f in paths]
    times=np.array([(t-dates[0]).total_seconds() for t in dates])
    assert np.all(np.diff(times)>0) and meta['side']==512
    origin=np.asarray(meta['crop_xy'],np.int64)
    return paths,ids,times,origin,np.asarray(np.asarray(meta['xy'])-origin,np.float32)
def decode(item):
    p,(u,v)=item
    start=perf_counter()
    with Image.open(p) as f:
        if f.mode!='L' or f.size!=(1440,1080):raise ValueError(p)
        im=np.array(f.crop((u,v,u+512,v+512)))
    return im,(perf_counter()-start)*1000
@torch.inference_mode()
def replay(log):
    with log.stage('load'):
        paths,ids,t,origin,query=data()
        model=CoTrackerOnlinePredictor(checkpoint=None,window_len=16,v2=False)
        model.model.load_state_dict(torch.load(VENDOR/'weights/scaled_online.pth',map_location='cpu',weights_only=True),strict=True)
        model=model.eval().cuda()
        q=torch.from_numpy(np.column_stack((np.zeros(3,np.float32),query)))[None].cuda()
        s=model.step
        assert s==8
        save(log.out/'configuration.json',dict(query=(query+origin).tolist(),crop=origin.tolist(),step=s,format='左上零基点，首张原图仅初始化一次',camera='single',initial=paths[0].name))
    with log.stage('recognition'):
        torch.cuda.synchronize()
        start=perf_counter();n=0;buffer=[]
        first_estimate=np.full((len(ids),3,2),np.nan)
        available=np.zeros((len(ids),3),bool)
        calls=[]
        with ThreadPoolExecutor(3) as pool:
            while n<len(ids):
                stop=min(len(ids),n+s if n else 2*s)
                at=now()
                a=perf_counter()
                im,dt=zip(*pool.map(decode,zip(paths[n:stop],itertools.repeat(origin))))
                buffer=buffer[s:]+list(im)
                chunk=np.stack(buffer)
                b=perf_counter()
                x=torch.from_numpy(chunk).cuda()[None,:,None].expand(-1,-1,3,-1,-1).float().contiguous()
                torch.cuda.synchronize()
                c=perf_counter()
                if n==0:model(x,is_first_step=True,queries=q,add_support_grid=False)
                pos,vis=model(x,is_first_step=False,add_support_grid=False)
                torch.cuda.synchronize()
                d=perf_counter()
                assert pos.shape==(1,stop,3,2) and vis.shape==(1,stop,3)
                first_estimate[n:stop]=pos[0,n:].cpu().numpy()+origin
                available[n:stop]=vis[0,n:].cpu().numpy()
                end=perf_counter();ready=now()
                item=log.call('online','single',ids[stop-len(buffer):stop].tolist(),3,b-a,c-b,d-c,end-a,torch.cuda.max_memory_allocated()/2**30)
                for j in range(n,stop):
                    calls.append([ids[j],paths[j].name,paths[j].name[4:21],t[j],item['call_id'],at,ready,ids[stop-1],t[stop-1]-t[j],dt[j-n],d-c,end-a])
                    log.times.append(['single',ids[j],dt[j-n],(d-c)*1000,(end-b)*1000,(end-a)*1000,(end-a)>(t[stop-1]-t[max(n-1,0)])])
                n=stop
                log.status['completed_images']=n
                if n%64==0 or n==len(ids):
                    log.update(frame=int(ids[n-1]))
                    print(now(),n,round(n/(end-start),2))
            full=pos[0].cpu().numpy()+origin
            final_visible=vis[0].cpu().numpy()
        wall=perf_counter()-start
        np.savez(log.out/'tracks.npz',frame=ids,t=t,xy=full,visible=final_visible,online=first_estimate,online_visible=available,initial=query+origin)
        save(log.out/'recognition_complete.json',dict(frames=n,wall_seconds=wall,fps=n/wall,network_seconds=sum(z['total_seconds'] for z in log.calls),available=available.sum(0).tolist(),
             final_available=final_visible.sum(0).tolist(),max_update_px=float(np.max(np.linalg.norm(full-first_estimate,axis=2))),
             note='每窗计算为共享用时，逐帧记录首次输出，最终坐标以整段跟踪完成时为准。'))
        log.flush()
        table(log.art/'采集与处理时间.csv','帧号,图片名,原始时间戳,相对秒,窗口编号,处理开始_北京时间,首次就绪_北京时间,本窗末帧,采集等待_秒,单图解码_毫秒,该窗前向_秒,该窗计算及解码_秒'.split(','),calls)
        assert np.isfinite(full[final_visible]).all()
        log.update(recognition_complete=True)
    with log.stage('export'):
        table(log.art/'原始跟踪坐标.csv','图片名,相机,帧号,原始时间戳,相对时间_秒,图案,可见,原图x_top,原图y_top,首报x,首报y,首次可见'.split(','),
            ([p.name,'single',ids[i],p.name[4:21],t[i],label,bool(final_visible[i,k]),*full[i,k],*first_estimate[i,k],bool(available[i,k])] for i,p in enumerate(paths) for k,label in enumerate(LABELS)))
        log.update(export_complete=True)
if __name__=='__main__':
    with Session('v7.4_CoTracker3','三种图案首帧查询',2019,'frame_000414-frame_002432') as log:replay(log)
