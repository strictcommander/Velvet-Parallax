"""本版固定网络的原生推理。"""
from tracks import ROOT
import torch
import numpy as np
def load(name):
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP
    model = TAPNextPP.from_checkpoint(str(ROOT / 'Model/TAPNext++/tapnextpp_512.ckpt'), device='cuda', input_resolution=512)
    return model.eval().cuda()

def predict(name, model, rgb, xy, v=None):
    if v is None and name != 'next':
        v = torch.as_tensor(rgb, device='cuda', dtype=torch.float32)[None]
    state = None
    coords = []
    seen = []
    for i, f in enumerate(rgb):
        p, b, state = model.track_frame(f[..., ::-1], query_points_xy=xy + 0.5 if i == 0 else None, state=state, autocast=False)
        coords.append(p - 0.5)
        seen.append(b)
    return (np.array(coords), np.array(seen))
