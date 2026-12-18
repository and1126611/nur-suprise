"""numpy 전용 2D 기하 유틸리티 (shapely 의존 없음).

좌표 규칙: 전역(지도) 좌표, 단위 m. 각도는 rad, (-pi, pi]로 wrap.
agent 프레임: 원점 = t0 위치, +x = t0 heading, +y = 왼쪽.
"""
from __future__ import annotations

import numpy as np
from matplotlib.path import Path
from scipy import ndimage


def wrap(a):
    """각도를 (-pi, pi]로 감싼다. 스칼라·배열 모두 지원."""
    a = np.asarray(a, dtype=float)
    out = np.mod(a + np.pi, 2 * np.pi) - np.pi
    out = np.where(out == -np.pi, np.pi, out)
    return out if out.ndim else float(out)


def to_agent_frame(xy: np.ndarray, x0: float, y0: float, yaw0: float) -> np.ndarray:
    """전역 좌표 (N,2) → t0 agent 프레임 (N,2)."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    c, s = np.cos(yaw0), np.sin(yaw0)
    d = xy - np.array([x0, y0])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)


def from_agent_frame(xy: np.ndarray, x0: float, y0: float, yaw0: float) -> np.ndarray:
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    c, s = np.cos(yaw0), np.sin(yaw0)
    return np.stack([c * xy[:, 0] - s * xy[:, 1] + x0, s * xy[:, 0] + c * xy[:, 1] + y0], axis=1)


def point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """점 (N,2)와 선분 집합 a,b (M,2) 사이 거리 (N,M)."""
    p = p[:, None, :]
    ab = (b - a)[None, :, :]
    ap = p - a[None, :, :]
    denom = np.maximum((ab ** 2).sum(-1), 1e-12)
    t = np.clip((ap * ab).sum(-1) / denom, 0.0, 1.0)
    proj = a[None, :, :] + t[..., None] * ab
    return np.linalg.norm(p - proj, axis=-1)


class Polygon:
    """단순 다각형 (구멍 없음). vertices (N,2), 닫힘 여부 무관."""

    def __init__(self, vertices: np.ndarray, pid=None):
        v = np.asarray(vertices, dtype=float)[:, :2]
        if len(v) > 1 and np.allclose(v[0], v[-1]):
            v = v[:-1]
        if len(v) < 3:
            raise ValueError("polygon needs >= 3 vertices")
        self.v = v
        self.id = pid
        self.bbox = np.array([v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max()])
        self._path = Path(np.vstack([v, v[:1]]), closed=True)

    def contains(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        return self._path.contains_points(pts)

    def boundary_distance(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        a, b = self.v, np.roll(self.v, -1, axis=0)
        return point_segment_distance(pts, a, b).min(axis=1)

    def distance(self, pts: np.ndarray) -> np.ndarray:
        """내부면 0, 외부면 경계까지 거리."""
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        d = self.boundary_distance(pts)
        return np.where(self.contains(pts), 0.0, d)


class PolySet:
    """다각형 집합에 대한 포함·거리 질의 (bbox 사전 필터)."""

    def __init__(self, polys: list[Polygon]):
        self.polys = list(polys)
        self.bboxes = np.array([p.bbox for p in self.polys]) if self.polys else np.zeros((0, 4))

    def __len__(self):
        return len(self.polys)

    def _candidates(self, pt: np.ndarray, radius: float) -> np.ndarray:
        if not len(self.polys):
            return np.zeros(0, dtype=int)
        b = self.bboxes
        m = (pt[0] >= b[:, 0] - radius) & (pt[0] <= b[:, 2] + radius) & \
            (pt[1] >= b[:, 1] - radius) & (pt[1] <= b[:, 3] + radius)
        return np.nonzero(m)[0]

    def containing(self, pt) -> list[int]:
        pt = np.asarray(pt, dtype=float)
        return [i for i in self._candidates(pt, 0.0) if self.polys[i].contains(pt[None])[0]]

    def contains_any(self, pt) -> bool:
        return len(self.containing(pt)) > 0

    def min_distance(self, pt, max_dist: float = 50.0) -> float:
        """가장 가까운 다각형까지 거리 (내부면 0). max_dist 밖이면 inf."""
        pt = np.asarray(pt, dtype=float)
        best = np.inf
        for i in self._candidates(pt, max_dist):
            d = float(self.polys[i].distance(pt[None])[0])
            best = min(best, d)
        return best if best <= max_dist else np.inf

    def nearest(self, pt, max_dist: float = 50.0) -> tuple[int | None, float]:
        pt = np.asarray(pt, dtype=float)
        best, bi = np.inf, None
        for i in self._candidates(pt, max_dist):
            d = float(self.polys[i].distance(pt[None])[0])
            if d < best:
                best, bi = d, i
        return (bi, best) if best <= max_dist else (None, np.inf)


class Polyline:
    """중심선 (N,2). 최근접 점의 heading, 부호 있는 횡방향 오프셋."""

    def __init__(self, pts: np.ndarray):
        p = np.asarray(pts, dtype=float)[:, :2]
        if len(p) < 2:
            raise ValueError("polyline needs >= 2 points")
        self.p = p
        seg = np.diff(p, axis=0)
        self.seg_heading = np.arctan2(seg[:, 1], seg[:, 0])
        self.length = float(np.linalg.norm(seg, axis=1).sum())

    def project(self, pt) -> tuple[float, float, float]:
        """(거리, 해당 지점 heading, 부호 있는 횡오프셋(왼쪽 +))."""
        pt = np.asarray(pt, dtype=float).reshape(1, 2)
        a, b = self.p[:-1], self.p[1:]
        d = point_segment_distance(pt, a, b)[0]
        i = int(np.argmin(d))
        h = self.seg_heading[i]
        v = pt[0] - a[i]
        lat = -np.sin(h) * v[0] + np.cos(h) * v[1]
        return float(d[i]), float(h), float(lat)

    @property
    def heading_change(self) -> float:
        """시작 → 끝 heading 변화 (회전 방향 판정용)."""
        return float(wrap(self.seg_heading[-1] - self.seg_heading[0]))


class AreaRaster:
    """다각형 합집합을 격자로 래스터화해 내부 깊이·외부 거리를 O(1)로 조회.

    depth(pt): 내부 점에서 합집합 경계까지 거리 (외부 0)
    outside_distance(pt): 외부 점에서 합집합까지 거리 (내부 0)
    공유 변(인접 차선)은 경계로 취급되지 않는다 — 합집합이기 때문.
    """

    def __init__(self, polys: list[Polygon], res: float = 0.5, margin: float = 30.0):
        self.res = res
        if not polys:
            self.empty = True
            return
        self.empty = False
        bb = np.array([p.bbox for p in polys])
        self.x0, self.y0 = bb[:, 0].min() - margin, bb[:, 1].min() - margin
        x1, y1 = bb[:, 2].max() + margin, bb[:, 3].max() + margin
        self.nx = int(np.ceil((x1 - self.x0) / res))
        self.ny = int(np.ceil((y1 - self.y0) / res))
        mask = np.zeros((self.ny, self.nx), dtype=bool)
        for p in polys:
            i0 = max(int((p.bbox[0] - self.x0) / res) - 1, 0)
            i1 = min(int((p.bbox[2] - self.x0) / res) + 2, self.nx)
            j0 = max(int((p.bbox[1] - self.y0) / res) - 1, 0)
            j1 = min(int((p.bbox[3] - self.y0) / res) + 2, self.ny)
            if i1 <= i0 or j1 <= j0:
                continue
            gx = self.x0 + (np.arange(i0, i1) + 0.5) * res
            gy = self.y0 + (np.arange(j0, j1) + 0.5) * res
            X, Y = np.meshgrid(gx, gy)
            inside = p.contains(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
            mask[j0:j1, i0:i1] |= inside
        self.mask = mask
        self.depth_grid = ndimage.distance_transform_edt(mask) * res
        self.out_grid = ndimage.distance_transform_edt(~mask) * res

    def _idx(self, pts):
        pts = np.asarray(pts, dtype=float).reshape(-1, 2)
        i = np.floor((pts[:, 0] - self.x0) / self.res).astype(int)
        j = np.floor((pts[:, 1] - self.y0) / self.res).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return np.clip(i, 0, self.nx - 1), np.clip(j, 0, self.ny - 1), ok

    def inside(self, pts) -> np.ndarray:
        if self.empty:
            return np.zeros(len(np.atleast_2d(pts)), dtype=bool)
        i, j, ok = self._idx(pts)
        return self.mask[j, i] & ok

    def depth(self, pts) -> np.ndarray:
        if self.empty:
            return np.zeros(len(np.atleast_2d(pts)))
        i, j, ok = self._idx(pts)
        return np.where(ok, self.depth_grid[j, i], 0.0)

    def outside_distance(self, pts) -> np.ndarray:
        if self.empty:
            return np.full(len(np.atleast_2d(pts)), np.inf)
        i, j, ok = self._idx(pts)
        return np.where(ok, self.out_grid[j, i], np.inf)
