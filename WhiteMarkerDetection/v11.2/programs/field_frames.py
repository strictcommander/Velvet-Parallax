"""现场外参仅使用开发时段中两组不重叠的原图。"""
def exposures(fold=2):
    if fold not in range(5):
        raise ValueError("非法留段编号")
    frames = [i for i in range(135, 871) if (i-135)//16 % 5 != fold]
    step = [round(k*(len(frames)-1)/45) for k in range(46)]
    if len(set(step)) != 46:
        raise ValueError('固定场景标定曝光重复')
    return tuple(frames[k] for k in step)
