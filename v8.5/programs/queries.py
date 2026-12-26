"""原图重新建立四个物理身份，不读取既有种子。"""
from tracks import *
from pipeline import image
import cv2
from reconstruction import export,save
def reference(gray):
    from independent_query import detect_markers, identify_aircraft
    cv2.setRNGSeed(0)
    answer = identify_aircraft(detect_markers(gray), gray)
    if not answer['ok']:
        return None
    return np.asarray([answer['markers_by_identity'][label]['center_top'] for label in FOUR], float)
