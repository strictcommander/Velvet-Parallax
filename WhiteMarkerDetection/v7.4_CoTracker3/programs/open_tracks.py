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
