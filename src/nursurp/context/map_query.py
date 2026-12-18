"""지도 질의 (클립 1개 단위로 생성). 라벨러와 맥락 특징이 공유한다."""
from __future__ import annotations

import numpy as np

from nursurp.io.loader import Lane, MapData
from nursurp.utils.geometry import AreaRaster, PolySet, to_agent_frame, wrap


class MapQuery:
    def __init__(self, m: MapData, raster_res: float = 0.5):
        self.m = m
        self.lanes: list[Lane] = [l for l in m.lanes if l.centerline is not None]
        self.id2idx = {l.id: i for i, l in enumerate(self.lanes)}
        self.has_neighbors = any(l.left or l.right for l in self.lanes)
        self.has_successors = any(l.successors for l in self.lanes)
        self._cl_bbox = np.array([[l.centerline.p[:, 0].min(), l.centerline.p[:, 1].min(),
                                   l.centerline.p[:, 0].max(), l.centerline.p[:, 1].max()]
                                  for l in self.lanes]) if self.lanes else np.zeros((0, 4))
        polys = [l.polygon for l in m.lanes if l.polygon is not None] + list(m.road_blocks)
        self.drivable = AreaRaster(polys, res=raster_res) if polys else None
        self.crosswalks = PolySet(m.crosswalks)
        self.intersections = PolySet(m.intersections)
        self.stops = PolySet(m.stop_polygons)

    # ── 차선 ──
    def _cands(self, x, y, r):
        b = self._cl_bbox
        if not len(b):
            return np.zeros(0, int)
        return np.nonzero((x >= b[:, 0] - r) & (x <= b[:, 2] + r) & (y >= b[:, 1] - r) & (y <= b[:, 3] + r))[0]

    def nearest_lane(self, x, y, yaw=None, max_dist: float = 2.5, max_dh: float = np.pi / 3) -> int | None:
        best, bi = np.inf, None
        for i in self._cands(x, y, max_dist):
            d, h, _ = self.lanes[i].centerline.project((x, y))
            if d > max_dist:
                continue
            dh = abs(wrap(h - yaw)) if yaw is not None and np.isfinite(yaw) else 0.0
            if dh > max_dh:
                continue
            cost = d + 2.0 * dh
            if cost < best:
                best, bi = cost, i
        return bi

    def lane_heading(self, x, y, max_dist: float = 4.0) -> float | None:
        best, bh = np.inf, None
        for i in self._cands(x, y, max_dist):
            d, h, _ = self.lanes[i].centerline.project((x, y))
            if d < best and d <= max_dist:
                best, bh = d, h
        return bh

    def adjacent(self, i: int | None, j: int | None) -> bool | None:
        """같은 방향 인접 차선이면 True. 정보 부족이면 None (라벨러가 기하 규칙으로 대체)."""
        if i is None or j is None:
            return None
        if i == j:
            return False
        a, b = self.lanes[i], self.lanes[j]
        if b.id in a.successors or a.id in b.successors:
            return False
        if self.has_neighbors:
            return b.id in (a.left, a.right) or a.id in (b.left, b.right)
        return self._geom_adjacent(a, b)

    @staticmethod
    def _geom_adjacent(a: Lane, b: Lane) -> bool:
        if a.is_connector or b.is_connector:
            return False
        mid = b.centerline.p[len(b.centerline.p) // 2]
        d, h, lat = a.centerline.project(mid)
        dh = abs(wrap(h - b.centerline.project(mid)[1]))
        return dh < np.radians(20) and 2.5 <= abs(lat) <= 5.0 and d <= 5.0

    def adjacent_sides(self, i: int | None) -> str:
        if i is None:
            return "none"
        a = self.lanes[i]
        left = right = False
        if self.has_neighbors:
            left, right = a.left is not None, a.right is not None
        else:
            for b in self.lanes:
                if b is a or not self._geom_adjacent(a, b):
                    continue
                mid = b.centerline.p[len(b.centerline.p) // 2]
                _, _, lat = a.centerline.project(mid)
                left |= lat > 0
                right |= lat < 0
        return {(False, False): "none", (True, False): "left", (False, True): "right", (True, True): "both"}[(left, right)]

    def upcoming_connectors(self, i: int | None, x, y, yaw, lookahead: float = 30.0) -> list[Lane]:
        """현재 차선 끝이 lookahead 안이면 그 뒤 connector 들. 후속 정보 없으면 기하 탐색."""
        if i is None:
            return []
        a = self.lanes[i]
        if a.is_connector:
            return [a]
        end = to_agent_frame(a.centerline.p[-1:], x, y, yaw)[0]
        if not (0 <= end[0] <= lookahead):
            return []
        if self.has_successors:
            out = []
            for sid in a.successors:
                j = self.id2idx.get(sid)
                if j is None:
                    continue
                b = self.lanes[j]
                if b.is_connector:
                    out.append(b)
                else:  # 한 단계 더
                    out += [self.lanes[k] for k in (self.id2idx.get(s) for s in b.successors)
                            if k is not None and self.lanes[k].is_connector]
            return out
        out = []
        for b in self.lanes:
            if not b.is_connector:
                continue
            st = to_agent_frame(b.centerline.p[:1], x, y, yaw)[0]
            h0 = b.centerline.seg_heading[0]
            if 0 <= st[0] <= lookahead + 5 and abs(st[1]) < 2.0 and abs(wrap(h0 - yaw)) < np.radians(45):
                out.append(b)
        return out

    def ray_hits(self, polyset: PolySet, x, y, yaw, length: float, step: float = 1.0) -> bool:
        if not len(polyset):
            return False
        for s in np.arange(0.0, length + 1e-6, step):
            if polyset.contains_any((x + s * np.cos(yaw), y + s * np.sin(yaw))):
                return True
        return False

    def stop_distance_ahead(self, x, y, yaw, max_dist: float = 60.0) -> float:
        best = np.inf
        for p in self.stops.polys:
            c = to_agent_frame(p.v.mean(0, keepdims=True), x, y, yaw)[0]
            if 0 <= c[0] <= max_dist and abs(c[1]) < 4.0:
                best = min(best, c[0])
        return best
