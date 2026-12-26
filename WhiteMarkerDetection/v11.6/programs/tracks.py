"""本版输入与测量编号。所有相对路径均从当前版本根目录解析。"""
from pathlib import Path
import csv, json, itertools, os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT
SCRATCH = Path(os.environ['RUN_SCRATCH'])
CAMS = json.loads(os.environ['ACTIVE_CAMERAS'])
AIR = tuple(CAMS)
MARKS = ['main_left','main_right','tail_left','tail_right']
FOUR = tuple(MARKS)
THREE = ('saddle','ring','speckle')
FIRST = 135
FRAMES = np.arange(FIRST,871)
HEAT = 'Model/HeatmapCNN/network.pt'


def files(cam, frame):
    return ROOT/'input'/cam/f'frame_{frame:06d}.bmp'


def validation_frames(fold=2):
    if fold not in range(5):
        raise ValueError('留段编号应在零至四之间')
    return ((FRAMES-FIRST)//16)%5 == fold
