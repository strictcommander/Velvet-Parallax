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
    if job['version'] != 'v11.7' or plan.name != 'v11.7':
        raise ValueError('版本不匹配')
    if job['check']:
        import importlib
        from four_points import prepare_reader
        prepare_reader(plan.name)
        for module in plan.modules:
            importlib.import_module(module)
        print(plan.name, '本版源码与运行库可导入')
        return
    job['input'] = str(ROOT/'input')
    job['camera_source'] = str(ROOT/'raw_camera.json')
    from pipeline import clock
    from four_points import replay
    frames = range(job['first'], job['last']+1)
    if job['crossfit_five']:
        from crossfit import validate
        result=validate(job,out,frames)
        save(out/'execution.json',result)
        return
    from field_calibration import current
    calib = current(ROOT/'input', job['camera_source'], ROOT/'station_landmarks.json', out)
    if any(size != (4096, 3000) for size in calib.size):
        raise ValueError('四机标定与原图尺寸不符')
    stamps = clock(ROOT/'input',frames)
    result = replay(plan,job,out,frames,calib,stamps)
    save(out/'execution.json', result)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
