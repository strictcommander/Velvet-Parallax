"""以开发段可追溯的黑点局部布局检索视角，重新识别身份。查询时不用拍摄帧号选模板。"""
from dataclasses import dataclass
import cv2
import numpy as np
from black_data import holdout
from black_link import view, neighbor_scale, dot_descriptor, symmetric
from black_motion import camera_proposals
from black_chains import isolated


@dataclass
class KeyView:
    frame: int
    camera: int
    coordinates: np.ndarray
    labels: np.ndarray
    descriptor: np.ndarray


def sample(pool, frame, k, P, mask):
    ids = pool.select(frame, cameras=(k,), mask=mask)
    rows = isolated(pool, ids)
    if len(rows) < 4:
        return None
    xy = view(pool.xy[rows], P[k])
    spacing = neighbor_scale(xy)
    signature = dot_descriptor(xy, spacing)
    return rows, xy, signature, spacing


def reciprocal(similarity):
    j = np.argmax(similarity, 1)
    i = np.arange(len(j))
    ok = (np.argmax(similarity, 0)[j] == i) & (similarity[i, j] > 0.)
    return i[ok], j[ok]


class Atlas:
    def __init__(self):
        self.views = []

    def extend(self, pool, P, frames, ids, mask, stride=1):
        """仅把同一相机中真实测得的黑点保存在索引内，绝不保存预测像素。"""
        if np.any(holdout(frames)) or not np.isin(frames, pool.frames).all():
            raise ValueError('视角库只允许本项目指定的开发时段')
        if ids.shape[:2] != (len(frames), len(P)) or stride < 1:
            raise ValueError('输入时段或相机个数有误')
        indices = np.unique(np.r_[np.arange(0, len(frames), stride), len(frames)-1])
        for i in indices:
            for k in range(len(P)):
                item = sample(pool, frames[i], k, P, mask)
                if item is None:
                    continue
                rows, xy, signature, _ = item
                _, ia, ib = np.intersect1d(ids[i, k], pool.candidate_id[rows], return_indices=True)
                if len(ia) >= 4:
                    self.views.append(KeyView(int(frames[i]), k, xy[ib], ia, signature[ib]))
        return len(self.views)

    def serialize(self):
        if not self.views:
            raise ValueError('无开发数据可供检索')
        return dict(frame=np.array([s.frame for s in self.views], int),
                    camera=np.array([s.camera for s in self.views], int),
                    offset=np.r_[0, np.cumsum([len(s.labels) for s in self.views])],
                    coordinates=np.vstack([s.coordinates for s in self.views]),
                    labels=np.concatenate([s.labels for s in self.views]),
                    descriptor=np.vstack([s.descriptor for s in self.views]))

    @classmethod
    def restore(cls, values):
        library = cls()
        if holdout(values['frame']).any():
            raise ValueError('视角库污染了外部留出时段')
        for j, (f, c) in enumerate(zip(values['frame'], values['camera'])):
            sub = slice(*values['offset'][j:j+2])
            library.views.append(KeyView(int(f), int(c), values['coordinates'][sub],
                                 values['labels'][sub], values['descriptor'][sub]))
        return library

    def matches(self, query, k, *, same_camera, avoid=None):
        rows, xy, descriptor, spacing = query
        alignments = []
        for item in self.views:
            if same_camera and item.camera != k or avoid is not None and item.frame in avoid:
                continue
            sim = item.descriptor @ descriptor.T
            left, right = reciprocal(sim)
            if len(left) < 4:
                continue
            affine, keep = cv2.estimateAffine2D(item.coordinates[left], xy[right],
                                  ransacReprojThreshold=spacing/4., maxIters=2000,
                                  confidence=.999, refineIters=12)
            if affine is None or int(keep.sum()) < 4:
                continue
            a, b, residual = symmetric(item.coordinates, xy, np.vstack((affine,[0,0,1.])),
                                       spacing/3.)
            if len(a) < 4:
                continue
            evidence = np.sum(1.-(residual*3/spacing)**2)
            alignments.append((float(evidence), item.labels[a], rows[b], item.frame, item.camera))
        return sorted(alignments, key=lambda a:-a[0])

    def proposals(self, pool, frame, T, P, body, mask, cameras, tolerance,
                  *, per_cam, same_camera=True, avoid=None):
        poses, info = [], []
        for k in cameras:
            query = sample(pool, frame, k, P, mask)
            if query is None:
                continue
            records = self.matches(query, k, same_camera=same_camera, avoid=avoid)
            for evidence, ids, rows, f, cam in records[:per_cam]:
                branches = camera_proposals(T,P,k,body,ids,pool.xy[rows],tolerance)
                info.append((k, f, cam, len(ids), evidence, len(branches)))
                poses.extend(branches)
        return poses, info
