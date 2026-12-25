"""同一批飞机图、相同首帧种子、相同长度。非首帧参考只在推理结束后评估。"""
import time,sys
from tracks import *
from PIL import Image
import torch
MODELS={'co':'v7_CoTracker3','boots':'v7.1_BootsTAPIR','next':'v7.2_TAPNext++'}
def make_inputs():
    # 从每个视角不重叠的完整时段中等间距取样，查询点仅由首帧决定。
    ref=legacy()
    inputs=[]
    for c in range(4):
        valid=np.flatnonzero(np.isfinite(ref[:-15,c,:,0]).all(1))
        starts=[]
        for i in valid:
            if not starts or i-starts[-1]>=16:starts.append(i)
        for i in starts:
            inputs.append((c,int(i),ref[i,c].copy()))
    return inputs
def frames(c,i):
    data=[]
    for f in FRAMES[i:i+16]:
        with Image.open(files(CAMS[c],f)) as im:
            assert im.size==(4096,3000)
            s=np.asarray(im.resize((512,375),Image.Resampling.BOX))
            data.append(np.pad(s,((68,69),(0,0))))
    return np.repeat(np.stack(data)[...,None],3,axis=-1)
def load(name):
    if name=='co':
        from cotracker.predictor import CoTrackerOnlinePredictor
        model=CoTrackerOnlinePredictor(checkpoint=None,window_len=16,v2=False)
        weights=ROOT/'Model/CoTracker3/scaled_online.pth'
        model.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    if name=='boots':
        from tapnet.torch import tapir_model
        model=tapir_model.TAPIR(pyramid_level=1,use_casual_conv=True)
        weights=ROOT/'Model/BootsTAPIR/causal_bootstapir_checkpoint.pt'
        model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    if name=='next':
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        model=TAPNextPP.from_checkpoint(str(ROOT/'Model/TAPNext++/tapnextpp_512.ckpt'),device='cuda',input_resolution=512)
    return model.eval().cuda()
def predict(name,model,rgb,xy,v=None):
    if v is None and name!='next':v=torch.as_tensor(rgb,device='cuda',dtype=torch.float32)[None]
    if name=='co':
        pts=torch.tensor(np.column_stack((np.zeros(4),xy)),device='cuda',dtype=torch.float32)[None]
        video=v.permute(0,1,4,2,3)
        model(video,is_first_step=True,queries=pts,add_support_grid=False)
        p,vis=model(video,is_first_step=False,add_support_grid=False)
        return p[0].cpu().numpy(),vis[0].cpu().numpy()
    if name=='boots':
        pts=torch.tensor(np.column_stack((np.zeros(4),xy[:,::-1]+.5)),device='cuda',dtype=torch.float32)[None]
        video=v/127.5-1
        q=model.get_query_features(video[:,:1],is_training=False,query_points=pts,feature_grids=model.get_feature_grids(video[:,:1],is_training=False))
        init=model.construct_initial_causal_state(4,len(q.resolutions)-1)
        st=[{k:t.cuda() for k,t in layer.items()} for layer in init]
        y=model.estimate_trajectories(video_size=video.shape[-3:-1],is_training=False,feature_grids=model.get_feature_grids(video,is_training=False),query_features=q,query_points_in_video=None,query_chunk_size=64,causal_context=st,get_causal_context=True)
        score=(1-y['occlusion'][-1].sigmoid())*(1-y['expected_dist'][-1].sigmoid())
        return y['tracks'][-1][0].transpose(0,1).cpu().numpy()-.5,score[0].T.cpu().numpy()>.5
    state=None
    coords=[];seen=[]
    for i,f in enumerate(rgb):
        p,b,state=model.track_frame(f[...,::-1],query_points_xy=xy+.5 if i==0 else None,state=state,autocast=False)
        coords.append(p-.5)
        seen.append(b)
    return np.array(coords),np.array(seen)
@torch.inference_mode()
def run(name):
    out=LAB/'output'/MODELS[name]
    out.mkdir()
    seq=make_inputs()
    model=load(name)
    pos=[];seen=[];ms=[]
    ref0=np.array([0.,68.])
    torch.cuda.synchronize()
    start=time.perf_counter()
    for c,i,xy in seq:
        rgb=frames(c,i)
        now=time.perf_counter()
        p,s=predict(name,model,rgb,((xy+.5)/8-.5+ref0).astype('f'))
        torch.cuda.synchronize()
        ms.append(1000*(time.perf_counter()-now))
        assert p.shape==(16,4,2) and s.shape==(16,4) and np.isfinite(p).all()
        pos.append((p-ref0+.5)*8-.5);seen.append(s)
        print(CAMS[c],int(i+FIRST),len(ms),len(seq),round(ms[-1],1),flush=True)
    elapsed=time.perf_counter()-start
    pos=np.array(pos);seen=np.array(seen)
    np.savez(out/'raw.npz',xy=pos,seen=seen,clips=np.array([[c,i] for c,i,_ in seq]),ms=ms,total=elapsed)
    truth=legacy()
    ref=np.stack([truth[i:i+16,c] for c,i,_ in seq])
    good=np.isfinite(ref[...,0])
    good[:,0]=False
    both=seen&good
    err=np.linalg.norm(ref-pos,axis=-1)
    res=dict(clips=len(seq),frames=16*len(seq),seconds=elapsed,fps=16*len(seq)/elapsed,network_fps=16000*len(ms)/sum(ms),expected=int(good.sum()),visible=int(both.sum()),below_1=int((both&(err<=1)).sum()),below_10=int((both&(err<=10)).sum()),px=np.percentile(err[both],[50,90,95,99]).tolist())
    print('RESULT',res)
    (out/'report.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
    run(sys.argv[1])
