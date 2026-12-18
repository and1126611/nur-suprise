"""센서를 제외한 선택 다운로드.

경우 A  : 저장소에 파일이 개별 업로드 → snapshot_download(allow_patterns)
경우 B1 : 클립별 비압축 .tar → HfFileSystem(Range 요청).
          fetch_clip_tail: 비센서가 tar 끝 ~1% 에 몰려 있으므로 끝부분만 받음 (Day 0 측정: 클립당 수 초)
          fetch_clip_selective: 처음부터 헤더를 순회하며 센서를 seek 로 건너뜀 (멤버당 요청 1회, 클립당 ~15분)
경우 B2 : 압축 아카이브(.tar.gz/.tar.zst 등) 또는 Range 가 비효율 → 전체 스트리밍하며 필요한 멤버만 저장

devkit 공식 다운로더(python -m nureasoning.dataset.download)는 센서까지 모두 받는다.
"""
from __future__ import annotations

import io
import tarfile
import time
from pathlib import Path, PurePosixPath

KEEP_PREFIXES = ("metadata.json", "map.pkl", "ego_state/", "annotations/", "reasoning/")
ARCHIVE_EXTS = (".tar.gz", ".tar.zst", ".tgz", ".tar")


def clip_stem(path: str) -> str:
    """아카이브 경로 → 클립 이름. 파일명 안의 점(날짜)은 유지: 'a/2026.02.11_x.tar' → '2026.02.11_x'."""
    name = PurePosixPath(path).name
    for e in ARCHIVE_EXTS:
        if name.endswith(e):
            return name[: -len(e)]
    return name


def vehicle_id(path: str) -> str:
    """클립 이름의 차량 ID: '2026.02.11.18.00.55_PFDKB4AE6RF000069_0cd7….tar' → 'PFDKB4AE6RF000069'."""
    parts = clip_stem(path).split("_")
    return parts[1] if len(parts) >= 3 else ""


def vehicle_city_map(raw_root) -> dict[str, str]:
    """이미 받은 클립의 metadata.json(clip_location)으로 차량 ID → 도시 표를 만든다.
    nuReasoning 에서 차량은 한 도시에만 배치된다 (2,000 클립 확인: 두 도시에 걸친 차량 0).
    두 도시에 걸친 차량이 나오면 그 차량은 표에서 뺀다."""
    import json
    from pathlib import Path
    seen: dict[str, set] = {}
    for m in Path(raw_root).glob("data/*/*/*/*/metadata.json"):
        v = vehicle_id(m.parent.name)
        if v:
            loc = json.loads(m.read_text(encoding="utf-8")).get("clip_location", "")
            seen.setdefault(v, set()).add(str(loc))
    return {v: next(iter(c)) for v, c in seen.items() if len(c) == 1}


def keep_member(name: str) -> bool:
    """tar 멤버 이름이 비센서 파일인지. 최상위 클립 폴더 유무 모두 허용 [Day 0 확인 후 확정]."""
    parts = PurePosixPath(name.lstrip("./")).parts
    for k in range(min(2, len(parts))):
        rel = "/".join(parts[k:])
        if rel.startswith(KEEP_PREFIXES):
            return True
    return False


def _safe_extract(tf: tarfile.TarFile, m: tarfile.TarInfo, out_dir: Path) -> None:
    target = (out_dir / m.name).resolve()
    if not str(target).startswith(str(out_dir.resolve())):
        raise ValueError(f"unsafe path in tar: {m.name}")
    try:
        tf.extract(m, out_dir, filter="data")
    except TypeError:  # 아주 오래된 3.10 패치 버전: filter 인자 없음
        tf.extract(m, out_dir)


def extract_selected(fileobj, out_dir: str | Path, stream: bool = False) -> dict:
    """열린 tar 파일 객체에서 비센서 멤버만 풀어낸다."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = "r|*" if stream else "r:"
    n_keep = n_skip = kept = 0
    order = []
    with tarfile.open(fileobj=fileobj, mode=mode) as tf:
        for m in tf:
            if len(order) < 30:
                order.append(m.name)
            if m.isfile() and keep_member(m.name):
                _safe_extract(tf, m, out_dir)
                n_keep += 1
                kept += m.size
            else:
                n_skip += 1
    return {"n_keep": n_keep, "n_skip": n_skip, "kept_bytes": kept, "first_members": order}


def fetch_clip_selective(repo_path: str, out_dir: str | Path, block_size: int = 1 << 16) -> dict:
    """경우 B1. repo_path 예: 'datasets/nureasoning/nuReasoning/data/validation/part_1/<clip>.tar'."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    t = time.time()
    with fs.open(repo_path, "rb", block_size=block_size) as f:
        info = extract_selected(f, out_dir, stream=False)
    info["sec"] = time.time() - t
    return info


def _first_header_offset(buf: bytes) -> int | None:
    """buf 안에서 512바이트 경계에 있는, 체크섬이 맞는 첫 tar 헤더 위치."""
    for off in range(0, len(buf) - 511, tarfile.BLOCKSIZE):
        if buf[off + 257:off + 262] != b"ustar":
            continue
        try:
            tarfile.TarInfo.frombuf(buf[off:off + tarfile.BLOCKSIZE], tarfile.ENCODING, "surrogateescape")
        except tarfile.HeaderError:
            continue
        return off
    return None


def _list_tail(buf: bytes) -> tuple[int, list[str]] | None:
    """tar 끝부분 buf 에서 끝까지 온전히 이어지는 헤더 사슬을 찾아 (시작 위치, 멤버 이름들)."""
    pos = 0
    while (off := _first_header_offset(buf[pos:])) is not None:
        off += pos
        try:
            with tarfile.open(fileobj=io.BytesIO(buf[off:]), mode="r:") as tf:
                names = [m.name for m in tf]
            if names:
                return off, names
        except (tarfile.TarError, EOFError):
            pass
        pos = off + tarfile.BLOCKSIZE   # 데이터 안의 가짜 헤더: 다음 후보로
    return None


def extract_tail(read_range, size: int, out_dir: str | Path, init_bytes: int = 32 << 20,
                 max_bytes: int = 512 << 20) -> dict:
    """경우 B1(끝부분). 비센서 멤버가 tar 끝에 몰려 있다는 [Day 0 확인] 배치를 이용한다.

    끝에서 init_bytes 를 받아 헤더 사슬을 찾고, 사슬의 첫 멤버가 비센서이거나 KEEP_PREFIXES 중
    빠진 것이 있으면 범위를 두 배로 늘려 다시 받는다. max_bytes 를 넘으면 ValueError (→ B2 사용).
    read_range(start, end) -> bytes 는 [start, end) 를 돌려준다.
    """
    n, rx, n_fetch = min(init_bytes, size), 0, 0
    while True:
        start = (size - n) // tarfile.BLOCKSIZE * tarfile.BLOCKSIZE
        buf = read_range(start, size)
        rx += len(buf)
        n_fetch += 1
        found = _list_tail(buf)
        if found:
            off, names = found
            rels = ["/".join(PurePosixPath(x.lstrip("./")).parts[1:]) for x in names]
            has_all = all(any(r.startswith(k) for r in rels) for k in KEEP_PREFIXES)
            if start == 0 or (not keep_member(names[0]) and has_all):
                break
        if start == 0:
            raise ValueError("tar 안에서 헤더를 찾지 못함")
        if n >= max_bytes:
            raise ValueError(f"끝 {n / 1e6:.0f}MB 안에 비센서 구간이 다 들어오지 않음 → B2(fetch_clip_stream) 사용")
        n = min(n * 2, max_bytes, size)
    info = extract_selected(io.BytesIO(buf[off:]), out_dir, stream=False)
    info.update(rx_bytes=rx, n_fetch=n_fetch, tail_bytes=len(buf) - off, size=size)
    return info


def fetch_clip_tail(repo_path: str, out_dir: str | Path, init_bytes: int = 32 << 20,
                    max_bytes: int = 512 << 20) -> dict:
    """경우 B1(끝부분). repo_path 예: 'datasets/nureasoning/nuReasoning/data/validation/part_1/<clip>.tar'."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    t = time.time()
    size = fs.info(repo_path)["size"]
    info = extract_tail(lambda s, e: fs.cat_file(repo_path, start=s, end=e), size, out_dir, init_bytes, max_bytes)
    info["sec"] = time.time() - t
    return info


def fetch_clip_stream(repo_path: str, out_dir: str | Path) -> dict:
    """경우 B2. 전체를 순차로 받으며 필요한 멤버만 저장 (tar 자체는 디스크에 남기지 않음)."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    t = time.time()
    with fs.open(repo_path, "rb", block_size=8 << 20) as f:
        info = extract_selected(f, out_dir, stream=True)
    info["sec"] = time.time() - t
    return info


def fetch_case_a(repo_id: str, local_dir: str | Path, clip_prefixes: list[str], workers: int = 8) -> str:
    """경우 A. clip_prefixes 예: ['data/validation/part_1/<clip>']."""
    from huggingface_hub import snapshot_download
    allow = [f"{c}/{k}*" for c in clip_prefixes for k in KEEP_PREFIXES]
    return snapshot_download(repo_id, repo_type="dataset", local_dir=str(local_dir),
                             allow_patterns=allow, max_workers=workers)


def net_bytes() -> int:
    """시스템 전체 수신 바이트 (측정은 다른 다운로드가 없을 때만 의미 있음)."""
    import psutil
    return int(psutil.net_io_counters().bytes_recv)


def log_name_of(path: str) -> str:
    """클립 파일·폴더 이름 → 주행 기록 이름(날짜_차량ID). 예: 2026.02.11.18.00.55_PFDKB4AE6RF000069_<token>.tar"""
    parts = clip_stem(path).split("_")
    return "_".join(parts[:2]) if len(parts) >= 3 else clip_stem(path)


def existing_logs(roots) -> set:
    """이미 받은 클립(metadata.json 이 있는 폴더)의 주행 기록 이름 집합."""
    out = set()
    for r in roots:
        for m in Path(r).glob("data/*/*/*/**/metadata.json"):
            out.add(log_name_of(m.parent.name))
    return out
