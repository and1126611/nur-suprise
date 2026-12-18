"""BEV 렌더링: 검토용 GIF·요약 PNG, 라벨 스팟 체크용 3패널 PNG.

검토용 렌더에는 점수·방법·지목 agent 를 표시하지 않는다(블라인드 유지).
agent 번호는 agent_numbers()로 결정되며 검토 양식의 key_agent 와 대응한다.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402

TL_COLOR = {"green": "#2ca02c", "yellow": "#e6b800", "red": "#d62728", "none": "#bbbbbb"}
TYPE_COLOR = {"vehicle": "#1f77b4", "pedestrian": "#ff7f0e"}


def agent_numbers(clip) -> dict[str, int]:
    """첫 등장 프레임 → track_id 순으로 1부터 번호."""
    first = clip.agents.groupby("track_id")["frame"].min().reset_index().sort_values(["frame", "track_id"])
    return {t: i + 1 for i, t in enumerate(first["track_id"])}


def _bounds(clip, pad: float = 35.0, half: float = 70.0):
    if len(clip.ego):
        cx, cy = clip.ego["x"].median(), clip.ego["y"].median()
        ex = clip.ego["x"].max() - clip.ego["x"].min()
        ey = clip.ego["y"].max() - clip.ego["y"].min()
        h = max(half, max(ex, ey) / 2 + pad)
        return cx - h, cx + h, cy - h, cy + h
    a = clip.agents
    return a.x.min() - pad, a.x.max() + pad, a.y.min() - pad, a.y.max() + pad


def draw_map(ax, m, tl: dict | None = None):
    for l in m.lanes:
        if l.polygon is not None:
            fc = "#f0f0f0" if not l.is_connector else "#f7f7f7"
            ax.add_patch(MplPolygon(l.polygon.v, closed=True, fc=fc, ec="#d0d0d0", lw=0.4, zorder=0))
    for l in m.lanes:
        if l.centerline is not None:
            c = TL_COLOR.get((tl or {}).get(l.id, "none"), "#cccccc") if l.is_connector else "#cccccc"
            ax.plot(l.centerline.p[:, 0], l.centerline.p[:, 1], color=c, lw=0.8 if c == "#cccccc" else 2.0,
                    ls="--" if l.is_connector else "-", zorder=1)
    for p in m.crosswalks:
        ax.add_patch(MplPolygon(p.v, closed=True, fc="none", ec="#555", hatch="////", lw=0.5, zorder=1))
    for p in m.intersections:
        ax.add_patch(MplPolygon(p.v, closed=True, fc="none", ec="#999", ls=":", lw=0.8, zorder=1))
    for p in m.stop_polygons:
        ax.add_patch(MplPolygon(p.v, closed=True, fc="#d62728", alpha=0.25, ec="none", zorder=1))


def _box(x, y, yaw, L, W):
    L = L if np.isfinite(L) else 4.5
    W = W if np.isfinite(W) else 1.9
    c, s = np.cos(yaw if np.isfinite(yaw) else 0.0), np.sin(yaw if np.isfinite(yaw) else 0.0)
    pts = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def _frame_artists(ax, clip, f, nums, tl_by_frame, highlight=None):
    ax.clear()
    draw_map(ax, clip.map, tl_by_frame.get(f))
    a = clip.agents[clip.agents["frame"] == f]
    for r in a.itertuples():
        col = TYPE_COLOR.get(r.agent_type, "#777")
        lw = 2.5 if highlight == r.track_id else 0.6
        if r.agent_type == "vehicle":
            ax.add_patch(MplPolygon(_box(r.x, r.y, r.yaw, r.length, r.width), closed=True, fc=col,
                                    alpha=0.8, ec="k", lw=lw, zorder=3))
        else:
            ax.scatter([r.x], [r.y], s=18 if highlight != r.track_id else 60, color=col, ec="k", lw=lw, zorder=3)
        ax.text(r.x, r.y + 1.6, str(nums.get(r.track_id, "?")), fontsize=6, ha="center", zorder=4, clip_on=True)
    e = clip.ego[clip.ego["frame"] == f]
    if len(e):
        e = e.iloc[0]
        ax.add_patch(MplPolygon(_box(e.x, e.y, e.yaw, 4.8, 2.0), closed=True, fc="#444", ec="k", zorder=3))
        ax.text(e.x, e.y + 1.8, "EGO", fontsize=6, ha="center", zorder=4, clip_on=True)


def render_clip_gif(clip, out_path: str | Path, frame_step: int = 2, fps: int = 10, review_id=None) -> Path:
    """20초 클립을 frame_step 간격으로(기본 2배속) GIF 로."""
    nums = agent_numbers(clip)
    tl_by_frame = {f: dict(zip(g["lane_id"], g["status"])) for f, g in clip.tl.groupby("frame")}
    x0, x1, y0, y1 = _bounds(clip)
    fig, ax = plt.subplots(figsize=(5, 5), dpi=90)
    frames = list(range(0, clip.n_frames, frame_step))

    def upd(f):
        _frame_artists(ax, clip, f, nums, tl_by_frame)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"#{review_id}  t={f / clip.hz:4.1f}s" if review_id is not None else f"t={f / clip.hz:4.1f}s",
                     fontsize=8)
        return []
    anim = FuncAnimation(fig, upd, frames=frames, blit=False)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out


def render_clip_summary(clip, out_path: str | Path, review_id=None) -> Path:
    """전체 궤적 요약: 모든 agent 경로 + 시작점 번호."""
    nums = agent_numbers(clip)
    x0, x1, y0, y1 = _bounds(clip)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    draw_map(ax, clip.map)
    for tid, g in clip.agents.groupby("track_id"):
        g = g.sort_values("frame")
        col = TYPE_COLOR.get(g["agent_type"].iloc[0], "#777")
        ax.plot(g["x"], g["y"], color=col, lw=1.0, alpha=0.8)
        ax.scatter(g["x"].iloc[-1], g["y"].iloc[-1], s=8, color=col, marker=">")
        ax.text(g["x"].iloc[0], g["y"].iloc[0], str(nums[tid]), fontsize=6, clip_on=True)
    if len(clip.ego):
        ax.plot(clip.ego["x"], clip.ego["y"], color="#444", lw=2, label="ego")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_title(f"#{review_id} summary" if review_id is not None else clip.token, fontsize=9)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def render_sample(clip, track_id: str, t0: int, out_path: str | Path, title: str = "",
                  hist: int = 20, fut: int = 30, half: float = 30.0) -> Path:
    """라벨 스팟 체크: (t0-2s, t0, t0+3s) 3패널, 대상 agent 강조 + 과거/미래 궤적."""
    nums = agent_numbers(clip)
    tl_by_frame = {f: dict(zip(g["lane_id"], g["status"])) for f, g in clip.tl.groupby("frame")}
    g = clip.agents[clip.agents["track_id"] == track_id].sort_values("frame")
    row = g[g["frame"] == t0]
    cx, cy = (row["x"].iloc[0], row["y"].iloc[0]) if len(row) else (g["x"].mean(), g["y"].mean())
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), dpi=100)
    for ax, f, name in zip(axes, (t0 - hist, t0, t0 + fut), ("t0-2s", "t0", "t0+3s")):
        _frame_artists(ax, clip, f, nums, tl_by_frame, highlight=track_id)
        past = g[(g["frame"] >= t0 - hist) & (g["frame"] <= t0)]
        futr = g[(g["frame"] > t0) & (g["frame"] <= t0 + fut)]
        ax.plot(past["x"], past["y"], color="#9467bd", lw=1.5)
        ax.plot(futr["x"], futr["y"], color="#e377c2", lw=1.5, ls="--")
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=8)
    fig.suptitle(title, fontsize=9)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
