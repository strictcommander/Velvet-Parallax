"""本版固定网络的原生推理。"""
from tracks import ROOT
import torch
import numpy as np
def load(name):
    from cotracker.predictor import CoTrackerOnlinePredictor
    model = CoTrackerOnlinePredictor(checkpoint=None, window_len=16, v2=False)
    weights = ROOT / 'Model/CoTracker3/scaled_online.pth'
    model.model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return model.eval().cuda()

def predict(name, model, rgb, xy, v=None):
    if v is None and name != 'next':
        v = torch.as_tensor(rgb, device='cuda', dtype=torch.float32)[None]
    pts = torch.tensor(np.column_stack((np.zeros(4), xy)), device='cuda', dtype=torch.float32)[None]
    video = v.permute(0, 1, 4, 2, 3)
    model(video, is_first_step=True, queries=pts, add_support_grid=False)
    p, vis = model(video, is_first_step=False, add_support_grid=False)
    return (p[0].cpu().numpy(), vis[0].cpu().numpy())
