"""预训练模型的分时段复测，按同一张图的原始编号记录调用、种子和误差。"""
from recording import *
from open_tracks import MODELS,load,make_inputs,frames,predict,torch
@torch.inference_mode()
def run(name):
    seq=make_inputs()
    ts,rel=ticks()
    with Session(MODELS[name],'片段复测',16*len(seq)) as log:
        log.update(frame_skipping=True,seed_source='仅片段首帧四个已识别点',sample_length=16,clips=len(seq))
        with log.stage('load'):
            model=load(name)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        with log.stage('recognition'):
            pos=[];seen=[];timing=[]
            t0=time.perf_counter()
            for j,(c,i,xy) in enumerate(seq):
                start=time.perf_counter()
                rgb=frames(c,i)
                a=time.perf_counter()
                tensor=torch.as_tensor(rgb,device='cuda',dtype=torch.float32)[None] if name!='next' else None
                torch.cuda.synchronize()
                b=time.perf_counter()
                shift=np.array([0.,68.])
                p,v=predict(name,model,rgb,((xy+.5)/8-.5+shift).astype('f'),tensor)
                torch.cuda.synchronize()
                end=time.perf_counter()
                assert p.shape==(16,4,2) and v.shape==(16,4)
                pos.append((p+.5-shift)*8-.5)
                seen.append(v)
                indices=FRAMES[i:i+16].tolist()
                log.call('track',CAMS[c],indices,4,a-start,b-a if tensor is not None else None,end-b,end-start,torch.cuda.max_memory_allocated()/2**30)
                for f in indices:
                    log.times.append([CAMS[c],f,(a-start)*1000/16,(end-b)*1000/16,(end-a)*1000/16,(end-start)*1000,(end-start)>.080])
                print(now(),CAMS[c],indices[0],j+1,len(seq),end-start)
                log.update(completed_images=16*(j+1),camera=CAMS[c],frame=indices[-1],last_record_ready_ms=(end-start)*1000)
            wall=time.perf_counter()-t0
            log.update(recognition_complete=True,wall_seconds=wall,aggregate_images_per_second=len(log.times)/wall)
        with log.stage('export'):
            pos=np.array(pos);seen=np.array(seen)
            np.savez(log.out/'raw.npz',xy=pos,seen=seen,clips=np.array([[c,i] for c,i,_ in seq]),ms=np.array([c['total_seconds']*1000 for c in log.calls]),total=wall)
            coords=[];status=[];captures=[]
            for j,(c,i,xy) in enumerate(seq):
                for l in range(16):
                    f=int(FRAMES[i+l])
                    captures.append([CAMS[c],f,ts[i+l,c],rel[i+l,c],j,l])
                    for m,identity in enumerate(MARKS):
                        y=pos[j,l,m]
                        ok=bool(seen[j,l,m])
                        state='query' if not l else ('predicted' if ok else 'occluded')
                        coords.append([CAMS[c],f,ts[i+l,c],identity,m+1,ok,*(y if ok else ('','')),state,'raw_tracker'])
                        status.append([CAMS[c],f,ts[i+l,c],identity,ok,state,'','raw_tracker'])
            table(log.out/(log.prefix+'_坐标明细.csv'),'camera,frame,timestamp,identity,point_number,identified,x_top,y_top,coordinate_source,model_quality'.split(','),coords)
            table(log.out/(log.prefix+'_识别结果.csv'),'camera,frame,timestamp,identity,identified,state,reason,model_quality'.split(','),status)
            table(log.art/'采集时间.csv','相机,帧号,原始时间戳,相对时间_秒,片段,片段内帧序'.split(','),captures)
            log.flush()
            log.update(export_complete=True)
        with log.stage('verification'):
            ref=legacy()
            xy_ref=np.stack([ref[i:i+16,c] for c,i,_ in seq])
            good=np.isfinite(xy_ref[...,0])
            good[:,0]=False
            both=seen&good
            err=np.linalg.norm(pos-xy_ref,axis=-1)
            assert np.isfinite(pos).all() and len(coords)==len(log.times)*4 and len(log.times)==16*len(seq)
            res=dict(clips=len(seq),frames=16*len(seq),seconds=wall,fps=16*len(seq)/wall,
                     network_fps=16*len(seq)/sum(o['total_seconds'] for o in log.calls),
                     expected=int(good.sum()),visible=int(both.sum()),below_1=int((both&(err<=1)).sum()),
                     below_10=int((both&(err<=10)).sum()),px=np.percentile(err[both],[50,90,95,99]).tolist(),
                     timing_note='同批共享开销按16帧摊分，ready 为整段完成时间，TAPNext++ 的传输由模型内部完成')
            save(log.out/'report.json',res)
            save(log.out/'verification_complete.json',dict(status='complete',passed=3,failed=0,accuracy_verified=False))
        print(MODELS[name],res,flush=True)
if __name__=='__main__':run(sys.argv[1])
