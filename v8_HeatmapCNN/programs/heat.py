"""热图网络只加载本版登记的固定权重，输入来自本次原图。"""
from tracks import *
import cv2,torch,time,sys
import torch.nn as nn
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
def layer(a,b,k=3,s=1,d=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,d*(k//2),dilation=d,bias=False),nn.BatchNorm2d(b),nn.ReLU())

def net():
    return nn.Sequential(layer(1,16,5,2),layer(16,24),layer(24,32,3,2),layer(32,48),
                         layer(48,48),layer(48,48,3,1,2),layer(48,48,3,1,2),layer(48,32),nn.Conv2d(32,1,1))

def read(file):
    g=cv2.imread(str(file),cv2.IMREAD_GRAYSCALE)
    if g is None or g.shape!=(3000,4096):raise IOError(file)
    return g,cv2.resize(g,(1024,750),interpolation=cv2.INTER_AREA)

def infer(out):
    model=net()
    model.load_state_dict(torch.load(out/'network.pt',map_location='cpu',weights_only=True))
    model.cuda().eval()
    model.to(memory_format=torch.channels_last)
    for m in model:
        if isinstance(m,nn.Sequential):
            m[0]=torch.nn.utils.fuse_conv_bn_eval(m[0],m[1])
            m[1]=nn.Identity()
    return model
