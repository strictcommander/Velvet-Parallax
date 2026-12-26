"""本版固定网络的原生推理。"""
from tracks import ROOT
import torch
import numpy as np
def load(name):
    from tapnet.torch import tapir_model
    model = tapir_model.TAPIR(pyramid_level=1, use_casual_conv=True)
    weights = ROOT / 'Model/BootsTAPIR/causal_bootstapir_checkpoint.pt'
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return model.eval().cuda()

def predict(name, model, rgb, xy, v=None):
    if v is None and name != 'next':
        v = torch.as_tensor(rgb, device='cuda', dtype=torch.float32)[None]
    pts = torch.tensor(np.column_stack((np.zeros(4), xy[:, ::-1] + 0.5)), device='cuda', dtype=torch.float32)[None]
    video = v / 127.5 - 1
    q = model.get_query_features(video[:, :1], is_training=False, query_points=pts, feature_grids=model.get_feature_grids(video[:, :1], is_training=False))
    init = model.construct_initial_causal_state(4, len(q.resolutions) - 1)
    st = [{k: t.cuda() for k, t in layer.items()} for layer in init]
    y = model.estimate_trajectories(video_size=video.shape[-3:-1], is_training=False, feature_grids=model.get_feature_grids(video, is_training=False), query_features=q, query_points_in_video=None, query_chunk_size=64, causal_context=st, get_causal_context=True)
    score = (1 - y['occlusion'][-1].sigmoid()) * (1 - y['expected_dist'][-1].sigmoid())
    return (y['tracks'][-1][0].transpose(0, 1).cpu().numpy() - 0.5, score[0].T.cpu().numpy() > 0.5)
