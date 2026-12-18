"""Day 0-1: HF 저장소 배포 방식 판별 (경우 A / B1_or_B2 / B2) + 선택적으로 B1 Range 추출 측정.

사용:
  hf auth login                     # 게이트 승인 후
  python scripts/00_probe_repo.py --path data/validation/part_1
  python scripts/00_probe_repo.py --path data/validation/part_1 --b1-test 3 --out /tmp/b1test

판정(설계서 2.2): 수신량 < tar 크기의 20% 이고 클립당 ≤ 120초면 B1, 아니면 B2.
"""
import _bootstrap  # noqa: F401

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from nursurp.io.fetch import fetch_clip_selective, fetch_clip_tail, net_bytes
from nursurp.io.probe import probe_repo
from nursurp.utils.cfg import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="nureasoning/nuReasoning")
    ap.add_argument("--path", default="data/validation/part_1")
    ap.add_argument("--b1-test", type=int, default=0, help="tar 몇 개로 B1 선택 추출을 측정할지")
    ap.add_argument("--b1-method", choices=["tail", "scan"], default="tail",
                    help="tail: tar 끝부분만 받음 / scan: 처음부터 헤더 순회 (느림)")
    ap.add_argument("--out", default="/tmp/nur_b1_test")
    ap.add_argument("--report", default="reports/day0_probe.md")
    a = ap.parse_args()

    info = probe_repo(a.repo, a.path)
    print(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    lines = [f"# Day 0 probe ({datetime.now():%Y-%m-%d %H:%M})", "", f"- repo: `{a.repo}` path: `{a.path}`",
             f"- 판정: **{info['case']}**", f"- 파일 {info['n_files']}개, 폴더 {info['n_dirs']}개, 확장자 {info['ext']}",
             f"- 총 {info['total_bytes'] / 1e12:.3f} TB, 평균 {info['mean_bytes'] / 1e9:.2f} GB", ""]

    if a.b1_test and info["case"] == "B1_or_B2":
        tars = [p for p, _ in info.get("examples", []) if p.endswith(".tar")][: a.b1_test]
        sizes = dict(info.get("examples", []))
        fetch = fetch_clip_tail if a.b1_method == "tail" else fetch_clip_selective
        lines += [f"## B1 측정 (`{a.b1_method}`)", "| 클립 | 초 | 수신 MB | tar MB | 수신/tar | 보존 MB | 멤버 keep/skip |", "|---|---|---|---|---|---|---|"]
        r = None
        for p in tars:
            nb0, t0 = net_bytes(), time.time()
            r = fetch(f"datasets/{a.repo}/{p}", Path(a.out) / Path(p).stem)
            rx = net_bytes() - nb0
            ratio = rx / max(sizes.get(p) or 1, 1)
            print(p, r["sec"], rx, ratio, r["first_members"][:10])
            lines.append(f"| {Path(p).stem} | {time.time() - t0:.0f} | {rx / 1e6:.0f} | {(sizes.get(p) or 0) / 1e6:.0f} | "
                         f"{ratio:.2f} | {r['kept_bytes'] / 1e6:.1f} | {r['n_keep']}/{r['n_skip']} |")
        lines += ["", "첫 멤버 순서(마지막 측정 클립):", "```", *(r["first_members"] if r else []), "```",
                  "", "판정 규칙: 수신/tar < 0.2 그리고 클립당 ≤ 120초 → B1, 아니면 B2"]
    rep = resolve(a.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    with open(rep, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")
    print(f"→ {rep}")


if __name__ == "__main__":
    main()
