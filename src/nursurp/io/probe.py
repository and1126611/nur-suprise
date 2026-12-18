"""Day 0 점검: 저장소 배포 방식 판별과 클립 구조 점검 (설계서 2.1, 2.3)."""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

from nursurp.io.fields import key_tree
from nursurp.io.loader import _load_pickle


_MULTI_EXTS = ("tar.gz", "tar.zst", "tar.bz2", "tar.xz", "tar.lz4")


def file_ext(path: str) -> str:
    """파일 확장자. 'a/2026.02.11_x.tar' → 'tar', 'c.tar.gz' → 'tar.gz' (파일명 안의 점은 무시)."""
    name = path.rsplit("/", 1)[-1].lower()
    for e in _MULTI_EXTS:
        if name.endswith("." + e):
            return e
    return name.rsplit(".", 1)[1] if "." in name else ""


def classify_entries(entries: list) -> dict:
    """list_repo_tree 결과 → 경우 A / B1_or_B2 / B2 판별. 모의 객체로 테스트 가능."""
    files = [e for e in entries if hasattr(e, "size") and e.size is not None and not getattr(e, "is_dir", False)]
    dirs = [e for e in entries if getattr(e, "is_dir", False) or type(e).__name__ == "RepoFolder"]
    files = [f for f in files if f not in dirs]
    exts = collections.Counter(file_ext(f.path) for f in files)
    total = sum(f.size for f in files)
    out = {"n_files": len(files), "n_dirs": len(dirs), "ext": dict(exts), "total_bytes": total,
           "mean_bytes": total / max(len(files), 1)}
    if dirs and not files:
        out["case"] = "A"
    elif exts.get("tar"):
        out["case"] = "B1_or_B2"
    elif files:
        out["case"] = "B2"
    else:
        out["case"] = "empty"
    return out


def probe_repo(repo_id: str, path_in_repo: str) -> dict:
    from huggingface_hub import HfApi
    api = HfApi()
    entries = list(api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo=path_in_repo, expand=True))
    for e in entries:
        e.is_dir = type(e).__name__ == "RepoFolder"
    out = classify_entries(entries)
    if out["case"] == "A":
        inner = list(api.list_repo_tree(repo_id, repo_type="dataset", path_in_repo=entries[0].path,
                                        recursive=True, expand=True))
        out["inner_example"] = [(e.path, getattr(e, "size", None)) for e in inner[:40]]
    else:
        out["examples"] = [(e.path, getattr(e, "size", None)) for e in entries[:5]]
    return out


def _dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def inspect_clip(clip_dir: str | Path, sch: dict) -> str:
    """클립 1개의 키 구조·크기·ID 연속성·좌표계 단서를 마크다운으로."""
    d = Path(clip_dir)
    lay = sch["layout"]
    lines = [f"## {d.name}", ""]
    meta = json.loads((d / lay["metadata"]).read_text(encoding="utf-8"))
    lines += ["### metadata.json", "```", *key_tree(meta, max_items=2), "```"]
    ann_files = sorted((d / lay["ann_dir"]).glob("*.pkl"))
    lines.append(f"- annotation 파일 수: {len(ann_files)}")
    if ann_files:
        a0 = _load_pickle(ann_files[0])
        lines += ["### annotations (첫 프레임)", f"type: {type(a0).__name__}", "```", *key_tree(a0, max_items=2), "```"]
    ego_files = sorted((d / lay["ego_dir"]).glob("*.pkl"))
    if ego_files:
        e0 = _load_pickle(ego_files[0])
        lines += ["### ego_state (첫 프레임)", "```", *key_tree(e0, max_items=2), "```"]
    if (d / lay["map"]).exists():
        m = _load_pickle(d / lay["map"])
        lines += ["### map.pkl", "```", *key_tree(m, max_depth=2, max_items=1), "```"]
    r_files = sorted((d / lay["reasoning_dir"]).glob("*.json"))
    if r_files:
        r0 = json.loads(r_files[0].read_text(encoding="utf-8"))
        lines += ["### reasoning (첫 프레임)", "```", *key_tree(r0, max_items=2), "```"]
    sizes = {k: _dir_bytes(d / v) for k, v in (("ego", lay["ego_dir"]), ("ann", lay["ann_dir"]),
                                                ("reasoning", lay["reasoning_dir"]))}
    sizes["map"] = (d / lay["map"]).stat().st_size if (d / lay["map"]).exists() else 0
    total = _dir_bytes(d)
    nonsensor = sum(sizes.values()) + (d / lay["metadata"]).stat().st_size
    lines += ["### 용량", f"- 비센서 합계: {nonsensor / 1e6:.1f} MB ({sizes})",
              f"- 폴더 전체: {total / 1e6:.1f} MB (센서 포함 시)"]
    # 스키마로 읽어 ID 연속성·정지 객체 좌표 안정성 확인
    try:
        from nursurp.io.loader import load_clip, track_continuity
        c = load_clip(d, sch, with_reasoning=False, link_tracks=False)
        lines += ["### 스키마 기반 점검",
                  f"- 프레임 수 {c.n_frames}, hz {c.hz:.1f}, location `{c.location}`",
                  f"- agent 유형 분포: {c.agents['agent_type'].value_counts().to_dict()}",
                  f"- track 연속률: {track_continuity(c.agents):.3f} (≥0.9 목표)",
                  f"- 속도 제공: {bool(c.agents['vx'].notna().mean() > 0.5)}, "
                  f"yaw 제공: {bool(c.agents['yaw'].notna().mean() > 0.5)}",
                  f"- blinker 비-unknown 비율: {(c.agents['blinker'] != 'unknown').mean():.3f}",
                  f"- 신호등 행 수: {len(c.tl)}, 상태: {c.tl['status'].value_counts().to_dict() if len(c.tl) else {}}",
                  f"- 지도: 차선 {sum(not l.is_connector for l in c.map.lanes)}, connector "
                  f"{sum(l.is_connector for l in c.map.lanes)}, 횡단보도 {len(c.map.crosswalks)}, "
                  f"교차로 {len(c.map.intersections)}, 정지폴리곤 {len(c.map.stop_polygons)}"]
        lines.append(f"- 좌표계 단서: {_frame_hint(c.agents, c.ego)}")
    except Exception as e:  # noqa: BLE001
        lines += ["### 스키마 기반 점검 실패", f"`{e!r}` → configs/schema.yaml 수정 필요"]
    return "\n".join(lines)


def _frame_hint(agents, ego) -> str:
    """전역 좌표면 agent–ego 거리가 작고(수십 m), ego 기준이면 agent 좌표 크기가 ego 좌표보다 훨씬 작다."""
    if agents.empty or ego.empty:
        return "판정 불가"
    e = ego.set_index("frame").reindex(agents["frame"].values)
    dist = np.hypot(agents["x"].values - e["x"].values, agents["y"].values - e["y"].values)
    mag_a = np.nanmedian(np.hypot(agents["x"].values, agents["y"].values))
    mag_e = np.nanmedian(np.hypot(ego["x"].values, ego["y"].values))
    guess = "global" if np.nanmedian(dist) < 0.5 * max(mag_e, 1.0) or mag_e < 100 else "ego?"
    return (f"median |agent-ego| = {np.nanmedian(dist):.1f} m, median |agent| = {mag_a:.1f} m, "
            f"median |ego| = {mag_e:.1f} m → 추정 `{guess}` (정지 객체를 BEV로 눈으로도 확인)")
