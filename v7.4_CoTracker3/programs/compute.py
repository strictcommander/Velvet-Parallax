"""只从当前隔离视图读取本版输入，拒绝历史结果。"""
from pathlib import Path
from types import SimpleNamespace
import sys
import json
import cv2
import numpy as np
from tracks import ROOT, AIR
from reconstruction import calibration, save


def main(out):
    cv2.setNumThreads(1)
    job = json.loads((out/'invocation.json').read_text(encoding='utf-8'))
    plan = SimpleNamespace(**job['plan'])
    if job['version'] != 'v7.4' or plan.name != 'v7.4':
        raise ValueError('版本不匹配')
    if job['check']:
        import importlib
        from cotracker.predictor import CoTrackerOnlinePredictor
        for module in plan.modules:
            importlib.import_module(module)
        print(plan.name, '本版源码与运行库可导入')
        return
    job['input'] = str(ROOT/'input')
    job['camera_source'] = str(ROOT/'raw_camera.json')
    from board_replay import run
    result = run(plan,job,out)
    save(out/'execution.json', result)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
