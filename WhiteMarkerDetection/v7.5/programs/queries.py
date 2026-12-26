"""本次首帧交互式查询。"""
import numpy as np
import cv2
def click(gray, ids):
    # 人工路径只接受当前原图窗口的点击事件，不接受旧坐标文件。
    selected = []
    win = 'Click in order: ' + ', '.join(ids)
    view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1152, round(1152*gray.shape[0]/gray.shape[1]))

    def record(event, x, y, flags, data):
        if event == cv2.EVENT_LBUTTONDOWN and len(selected) < len(ids):
            selected.append([x, y])
            cv2.drawMarker(view, (x, y), (0, 180, 255), cv2.MARKER_CROSS, 24, 3)
            cv2.imshow(win, view)

    cv2.setMouseCallback(win, record)
    try:
        cv2.imshow(win, view)
        while len(selected) < len(ids):
            if cv2.waitKey(50) == 27 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                raise InterruptedError('本轮选点已取消')
    finally:
        cv2.destroyWindow(win)
    points = np.asarray(selected, dtype=float)
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError('查询点重复')
    return points


def terminal_points(gray, ids, image_path):
    """远程无图形会话时，操作者对照本次首张原片逐个输入整数像素。"""
    import sys
    if not sys.stdin.isatty():
        raise ValueError('请使用交互终端，不接受坐标文件或管道')
    h, w = gray.shape
    print(f'本次首帧 {image_path}，左上角为 (0,0)，向右为 x，向下为 y', flush=True)
    names = {'saddle': '鞍点', 'ring': '圆环中心', 'speckle': '同一散斑'}
    points = []
    for key in ids:
        answer = input(f'{names[key]} ({key}) x,y > ')
        x, y = map(int, answer.split(','))
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError('查询坐标不在首帧范围内')
        if (x, y) in points:
            raise ValueError('查询点重复')
        points.append((x, y))
    return np.asarray(points, dtype=np.float64)
