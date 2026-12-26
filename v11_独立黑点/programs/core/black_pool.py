"""全幅暗峰原始索引。集合只能按原始帧、相机、开发划分和明示的测量规则读取。"""
from pathlib import Path
import json
import numpy as np
from black_data import FRAMES, CAMERAS, checked, holdout
from assign_spots import Views


class Pool:
    """每个候选用原始全图检测编号记录，防止同一个像素测量重复计数。"""
    data_fields = ('xy', 'xy_seed', 'xy_moment', 'frame', 'cam', 'candidate_id',
                   'minor', 'major', 'angle', 'gray', 'contrast', 'quality', 'rms',
                   'scale', 'response', 'sigma_x', 'sigma_y', 'cov_xy',
                   'plane_delta', 'static_a_delta', 'dark_corr', 'dark_amplitude')

    def __init__(self, folder, *, mode, require_all=True):
        if mode not in ('development', 'holdout', 'full'):
            raise ValueError('需要明确指定时段')
        self.mode = mode
        self.folder = Path(folder).resolve(strict=True)
        done = checked(self.folder/'pipeline_complete.json')
        cfg = checked(self.folder/'configuration.json')
        if not json.loads(done.read_text(encoding='utf8'))['completed']:
            raise RuntimeError('暗峰复核未完成')
        config = json.loads(cfg.read_text(encoding='utf8'))
        if tuple(config['cameras']) != CAMERAS:
            raise ValueError('相机顺序有误')
        frames = np.asarray(config['frames'], int)
        if (frames.ndim != 1 or not len(frames) or np.any(np.diff(frames) <= 0)
                or not np.isin(frames, FRAMES).all()):
            raise ValueError('原始帧号有误')
        if require_all and not np.array_equal(frames, FRAMES):
            raise ValueError('需要覆盖所有相机 736 个同步时刻')
        use = {'development': ~holdout(frames), 'holdout': holdout(frames),
               'full': np.ones(len(frames), dtype=bool)}[mode]
        self.frames = frames[use]
        if not len(self.frames):
            raise ValueError('该批次没有指定时段的观测')
        self.index = {int(f): i for i, f in enumerate(self.frames)}
        if 'parts' in config:
            self._read_parts(config['parts'])
            return
        with np.load(checked(self.folder/'artifacts'/'candidates.npz'), allow_pickle=False) as z:
            n = z['index_count']
            start = z['index_start']
            expected = (np.repeat(frames, len(CAMERAS)), np.tile(np.arange(len(CAMERAS)), len(frames)))
            if (not np.array_equal(expected[0], z['index_frame'])
                    or not np.array_equal(expected[1], z['index_cam'])
                    or not np.array_equal(holdout(expected[0]), z['index_holdout'])
                    or n.shape != (len(frames)*len(CAMERAS),) or np.any(n < 0)
                    or not np.array_equal(np.cumsum(n)-n, start)):
                raise ValueError('逐相机索引不连续')
            keep = np.repeat(use.repeat(len(CAMERAS)), n)
            counts = n[use.repeat(len(CAMERAS))]
            self.offset = np.r_[0, np.cumsum(counts)]
            for name in self.data_fields:
                arr = z[name][keep]
                if not np.isfinite(arr).all():
                    raise ValueError('已复核候选含非有限量 ' + name)
                setattr(self, name, arr)
        for expected_field, arr in zip(expected, (self.frame, self.cam)):
            if not np.array_equal(arr, np.repeat(expected_field[use.repeat(len(CAMERAS))], counts)):
                raise ValueError('暗峰实际帧相机与索引不符')
        if np.any(np.diff(self.candidate_id) <= 0) or np.any(self.candidate_id < 0):
            raise ValueError('全图原始编号重用或乱序')
        if np.any(self.minor <= 0) or np.any(self.major < self.minor):
            raise ValueError('暗斑直径无效')

    def _read_parts(self, parts):
        """按批次还原全局原始编号。开发模式连留出时段的观测文件都不打开。"""
        pieces = []
        offset = 0
        for i, info in enumerate(parts):
            rows = np.asarray(info['frames'], int)
            if (info['batch'] != i or info['raw_start'] != offset or len(rows) == 0
                    or info['static'] != f'static_{i:03d}' or holdout(rows).any() != holdout(rows).all()):
                raise ValueError('原图分段不连续或时段交叉')
            if np.isin(rows, self.frames).any():
                subset = Pool(self.folder.parent/info['static'], mode=self.mode, require_all=False)
                if (not np.array_equal(subset.frames, rows)
                        or np.any(subset.candidate_id >= info['raw_count'])):
                    raise ValueError('批内帧号或原始候选编号不符')
                subset.candidate_id += offset
                pieces.append(subset)
            offset += info['raw_count']
        if not pieces or not np.array_equal(self.frames, np.concatenate([s.frames for s in pieces])):
            raise ValueError('分批文件没有完整覆盖指定时段')
        counts = np.concatenate([np.diff(s.offset) for s in pieces])
        self.offset = np.r_[0, np.cumsum(counts)]
        for name in self.data_fields:
            setattr(self, name, np.concatenate([getattr(s, name) for s in pieces]))
            for s in pieces:
                delattr(s, name)

    def group(self, frame, cam=None):
        i = self.index[int(frame)] * len(CAMERAS)
        if cam is None:
            return slice(int(self.offset[i]), int(self.offset[i+len(CAMERAS)]))
        if cam not in range(len(CAMERAS)):
            raise ValueError('相机编号超界')
        return slice(int(self.offset[i+cam]), int(self.offset[i+cam+1]))

    def select(self, frame, *, cameras=tuple(range(len(CAMERAS))), mask=None):
        if len(set(cameras)) != len(cameras) or not cameras:
            raise ValueError('相机集合有误')
        rows = np.concatenate([np.arange(s.start, s.stop) for s in
                               [self.group(frame, c) for c in cameras]])
        if mask is not None:
            if mask.dtype.kind != 'b' or mask.shape != self.frame.shape:
                raise ValueError('选择器未覆盖所有观测')
            rows = rows[mask[rows]]
        return rows

    def views(self, T, P, frame, *, cameras=tuple(range(len(CAMERAS))), mask=None, scale=None):
        rows = self.select(frame, cameras=cameras, mask=mask)
        return Views(T, P, self.cam[rows], self.xy[rows], self.candidate_id[rows], cameras=cameras, scale=scale)

    def locate(self, ids):
        value = np.asarray(ids)
        index = np.searchsorted(self.candidate_id, value)
        if np.any(index == len(self.candidate_id)) or not np.array_equal(self.candidate_id[index], value):
            raise ValueError('身份分配引用了无效或未授权的原图候选')
        return index

    def validate(self, frames, associations, obs):
        """从最终对应反查暗峰测量，禁止把投影坐标当作实测值。"""
        if not np.array_equal(frames, self.frames):
            raise ValueError('输入和回放的时段不同')
        a = np.asarray(associations)
        if (a.shape != obs.shape[:-1] or a.shape[:2] != (len(frames), len(CAMERAS))
                or a.dtype.kind != 'i' or np.any(a < -1)):
            raise ValueError('身份索引维度或类型不正确')
        ok = a >= 0
        if not np.isnan(obs[~ok]).all() or not np.isfinite(obs[ok]).all():
            raise ValueError('实测值与编号缺失标志不符')
        if len(np.unique(a[ok])) != int(ok.sum()):
            raise ValueError('多个身份使用同一原图测量')
        row = self.locate(a[ok])
        t, c, _ = np.where(ok)
        if (not np.array_equal(self.frame[row], frames[t]) or not np.array_equal(self.cam[row], c)
                or not np.array_equal(self.xy[row], obs[ok])):
            raise ValueError('原始帧、相机或实测中心被改动')
        return int(ok.sum())
