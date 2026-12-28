"""单次交会的只读几何证据。只在本轮、本折、本帧和本来源侧进程间传递，不落盘、不接收历史结果。"""
from struct import Struct
from typing import NamedTuple
import numpy as np
from circles import simultaneous


# 帧、机位、实测行、本图编号、点、椭圆、边缘拟合误差和原方向矩阵；保留浮点原值，含零的符号。
_ROW = Struct('<4q10d')


def _model(a):
    return a.dtype.str, a.shape, a.strides, a.tobytes()


def _scope(frame, excluded, data, T, P, gate):
    if gate != 1. or not -1 <= excluded < len(P) or len(T) != len(P):
        raise ValueError('只允许最终一像素门、同一组相机模型')
    values = []
    for r in data:
        if r['frame'] != frame or r['camera'] == excluded or not 0 <= r['camera'] < len(P):
            raise ValueError('来源侧含错误的帧或机位')
        values.append(_ROW.pack(r['frame'], r['camera'], r['row'], r['index'], *r['point'],
                                *r['ellipse'], r['rms'], *r['precision'][0], *r['precision'][1]))
    return frame, excluded, gate, b''.join(values), _model(T), _model(P)


def _pack(a):
    if a.dtype.hasobject:
        raise TypeError('几何证据不接受对象数组')
    return a.dtype.str, a.shape, a.tobytes()


class FrameSolve(NamedTuple):
    scope: tuple
    proposals: tuple
    components: tuple
    solution: tuple

    def check(self, frame, excluded, data, T, P, gate):
        if self.scope != _scope(frame, excluded, data, T, P, gate):
            raise ArithmeticError('时刻、来源观测顺序或模型变更，不能传用首轮几何量')
        return self.proposals

    def positions(self, parts):
        if self.components != tuple(parts) or len(self.solution) != (3 if parts else 0):
            raise ArithmeticError('首轮候选组或批次不一致')
        return tuple(np.frombuffer(buf, dtype=dt).reshape(shape) for dt, shape, buf in self.solution)


def solve_side(frame, excluded, data, T, P, gate):
    """不含目标投影、轨迹、已接受组、标识或主解状态。失败批次也原样传递。"""
    key = _scope(frame, excluded, data, T, P, gate)
    evidence = []

    def record(proposals, components, arrays):
        evidence.append(FrameSolve(key, tuple(proposals), tuple(components), tuple(map(_pack, arrays))))

    result = simultaneous(data, T, P, gate, calibration=False, record=record)
    packet, = evidence
    return (*result, packet)
