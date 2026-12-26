"""同时提取四台相机局部极大值。"""
import torch
import numpy as np
from torch.nn import functional as F
@torch.inference_mode()
def detect(model,small):
    x=np.stack(small)
    t=torch.cuda.Event(enable_timing=True)
    events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
    t.record()
    x=torch.from_numpy(x).cuda()[:,None].float()/255.
    x=x.contiguous(memory_format=torch.channels_last)
    events[0].record()
    with torch.autocast('cuda',dtype=torch.float16):
        for i,layer in enumerate(model):
            x=layer(x)
            if i==3:events[1].record()
            if i==7:events[2].record()
        h=x.sigmoid().float()
    events[3].record()
    mask=(h==F.max_pool2d(h,3,1,1))&(h>=.12)
    b,_,v,u=mask.nonzero().T
    ans=torch.stack((b,u*16+1.5,v*16+1.5,h[b,0,v,u]),dim=1).cpu().numpy()
    return [ans[ans[:,0]==i,1:] for i in range(len(small))],t.elapsed_time(events[0])/1000,[a.elapsed_time(b)/1000 for a,b in zip(events,events[1:])]
