"""在已确定物理身份的椭圆上精测对称中心。"""
import spot_optics
from tracks import CAMS
from recording import now
from time import perf_counter
def paired_center(task, *, reader=spot_optics.window):
    frame, c, k, edge = task
    start, t0 = now(), perf_counter()
    image, origin = reader(CAMS[c], frame, *edge[1:3])
    t1 = perf_counter()
    point, quality = spot_optics.fit(image, edge[1:3]-origin, edge[3:5], edge[5])
    return (frame, c, k, point+origin, quality, start, now(), t1-t0, perf_counter()-t1)
