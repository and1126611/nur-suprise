"""Day 0 밤: 서브셋을 센서 없이 내려받는다 (경우 A / B1 / B2).

  caffeinate -i python scripts/01_fetch_subset.py --set data.fetch_mode=B1 data.n_clips_max=1000

- B1: tar 끝부분만 받음 (fetch_clip_tail, 클립당 수 초·tar의 ~2%). 끝부분에 비센서가 다 없으면
  그 클립만 B2(전체 스트리밍)로 자동 전환하고 로그에 fallback 을 남긴다.

- 이미 metadata.json 이 있는 클립은 건너뛴다 (중단 후 재실행 안전).
- 클립 선택은 seed 로 고정한 무작위 (location 은 내려받기 전엔 알 수 없으므로 02 단계에서 층화 확인).
- data.city_filter: 도시 이름 일부(예: pittsburgh)를 주면, 이미 받은 클립의 metadata 로 만든
  차량 ID → 도시 표로 후보를 미리 거른다 (차량은 한 도시에만 배치됨). 표에 없는 차량의 클립은 제외.
    python scripts/01_fetch_subset.py --run fetch_pit --set data.splits=[train] \
      "data.parts=[part_4,part_5,part_6,part_7,part_8,part_9,part_10]" data.n_clips_max=1000 data.city_filter=pittsburgh
- 결과 로그: data/runs/<run>/fetch_log.jsonl
- data.clip_list: 연구에 쓴 클립 목록(manifests/main.txt · eval2.txt · eval3.txt)을 그대로 받는다.
  저장소 목록 조회·무작위 선택·도시 할당량을 건너뛴다. 재현할 때는 이 방식을 쓴다 (make data-main 등).
    python scripts/01_fetch_subset.py --run fetch_eval3 --set paths.raw_root=data/raw/eval3 data.clip_list=manifests/eval3.txt
- 새 평가 세트(eval2)용 옵션
    data.city_map_root: 차량 ID → 도시 표를 만들 원본 (기본 paths.raw_root)
    data.exclude_logs_from: 이 원본들에 이미 받은 클립과 같은 주행(log_name)의 후보를 모두 제외
    data.city_quota: {도시 이름 일부: 개수} 이면 도시별로 그 수만큼 뽑는다 (n_clips_max 대신)
    --dry-run: 받지 않고 선택 결과(도시별 수, 주행 수)만 출력·저장
    python scripts/01_fetch_subset.py --run fetch_eval2 --dry-run --set paths.raw_root=data/raw/eval2 \
      data.splits=[train] "data.parts=[part_2,...,part_10]" data.city_map_root=data/raw/nureasoning \
      "data.exclude_logs_from=[data/raw/nureasoning]" "data.city_quota={las vegas: 600, pittsburgh: 600}"
"""
import _bootstrap  # noqa: F401

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from nursurp.io.fetch import (ARCHIVE_EXTS, clip_stem, existing_logs, fetch_case_a, fetch_clip_stream,
                              fetch_clip_tail, log_name_of, vehicle_city_map, vehicle_id)
from nursurp.utils.cfg import resolve
from nursurp.utils.cli import base_parser, setup


def list_items(repo: str, split: str, part: str, mode: str) -> list[str]:
    from huggingface_hub import HfApi
    api = HfApi()
    path = f"data/{split}/{part}" if split != "test" else "data/test"
    ents = list(api.list_repo_tree(repo, repo_type="dataset", path_in_repo=path))
    if mode == "A":
        return [e.path for e in ents if type(e).__name__ == "RepoFolder"]
    return [e.path for e in ents if e.path.endswith(ARCHIVE_EXTS)]


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--dry-run", action="store_true", help="받지 않고 선택 결과만")
    a = ap.parse_args()
    cfg, _, run_dir = setup(a)
    dc = cfg["data"]
    raw = resolve(cfg["paths"]["raw_root"])
    mode = dc["fetch_mode"]
    items = []
    clip_list = dc.get("clip_list")
    if clip_list:
        # manifests/*.txt: 연구에 쓴 클립 목록을 그대로 받는다 (저장소 목록·무작위 선택·할당량을 건너뜀).
        # 데이터셋이 점진적으로 공개되므로, 같은 seed라도 목록 기반 선택은 시점에 따라 달라질 수 있다.
        for ln in resolve(clip_list).read_text(encoding="utf-8").split():
            parts_ = ln.split("/")            # data/<split>/<part>/<clip>.tar
            items.append((parts_[1], parts_[2], ln))
        print(f"clip_list={clip_list}: {len(items)} 클립")
    for split in ([] if clip_list else dc["splits"]):
        for part in dc["parts"]:
            try:
                items += [(split, part, p) for p in list_items(dc["repo_id"], split, part, mode)]
            except Exception as e:  # noqa: BLE001
                print(f"skip {split}/{part}: {e!r}")
    excl = dc.get("exclude_logs_from") or []
    if excl:
        logs = existing_logs([resolve(r) for r in excl])
        n0 = len(items)
        items = [it for it in items if log_name_of(it[2]) not in logs]
        print(f"exclude_logs_from={excl}: 기존 주행 {len(logs)}개와 겹치는 후보 제외 {n0} → {len(items)}")
    city = dc.get("city_filter")
    quota = dc.get("city_quota")
    vmap = vehicle_city_map(resolve(dc["city_map_root"])) if dc.get("city_map_root") else (
        vehicle_city_map(raw) if (city or quota) else {})
    if city:
        n0 = len(items)
        items = [it for it in items if city.lower() in vmap.get(vehicle_id(it[2]), "").lower()]
        print(f"city_filter={city!r}: 차량 {sum(city.lower() in c.lower() for c in vmap.values())}대 · 후보 {n0} → {len(items)}")
    rng = np.random.default_rng(cfg["seed"])
    items = [items[i] for i in rng.permutation(len(items))]
    if quota:
        picked = []
        for cname, n in quota.items():
            pool = [it for it in items if cname.lower() in vmap.get(vehicle_id(it[2]), "").lower()]
            print(f"city_quota {cname!r}: 후보 {len(pool)} → {min(n, len(pool))}")
            picked += pool[:n]
        items = picked
    elif not clip_list:
        items = items[: dc["n_clips_max"]]
    if a.dry_run:
        import collections
        sel = [{"split": sp, "part": pt, "item": p, "log_name": log_name_of(p),
                "city": vmap.get(vehicle_id(p), "")} for sp, pt, p in items]
        (run_dir / "selection.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[dry-run] 선택 {len(sel)}개, 주행 {len({x['log_name'] for x in sel})}개, "
              f"도시 {dict(collections.Counter(x['city'] for x in sel))}, "
              f"part {dict(sorted(collections.Counter(x['part'] for x in sel).items()))} → {run_dir / 'selection.json'}")
        return
    print(f"mode={mode} 대상 {len(items)} 클립 → {raw}")
    log = open(run_dir / "fetch_log.jsonl", "a", encoding="utf-8")

    if mode == "A":
        prefixes = [p for _, _, p in items]
        fetch_case_a(dc["repo_id"], raw, prefixes, dc["fetch_workers"])
        return

    def job(it):
        split, part, p = it
        out = raw / "data" / split / part
        stem = clip_stem(p)
        if any((out / stem).glob("**/metadata.json")):
            return {"item": p, "skipped": True}
        repo_path = f"datasets/{dc['repo_id']}/{p}"
        fallback = None
        if mode == "B1":
            try:
                r = fetch_clip_tail(repo_path, out / stem)
            except ValueError as e:   # 비센서가 끝에 몰려 있지 않은 클립 → 이 클립만 B2
                fallback = str(e)
                r = fetch_clip_stream(repo_path, out / stem)
        else:
            r = fetch_clip_stream(repo_path, out / stem)
        r["item"] = p
        if fallback:
            r["fallback"] = fallback
        r.pop("first_members", None)
        return r

    t0, done = time.time(), 0
    with ThreadPoolExecutor(dc["fetch_workers"]) as ex:
        futs = {ex.submit(job, it): it for it in items}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"item": futs[f][2], "error": repr(e)}
            log.write(json.dumps(r, ensure_ascii=False) + "\n")
            log.flush()
            done += 1
            if done % 10 == 0:
                el = time.time() - t0
                print(f"{done}/{len(items)}  {el / 60:.1f} min  ETA {(len(items) - done) * el / done / 60:.0f} min")


if __name__ == "__main__":
    main()
