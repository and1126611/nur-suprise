"""Day 0-2: 내려받은 클립 폴더의 키 구조·용량·ID 연속성·좌표계 단서를 reports/day0_probe.md 에 추가.

사용:
  python scripts/00b_inspect_clip.py /path/clip_a /path/clip_b /path/clip_c
출력의 키 트리를 보고 configs/schema.yaml 의 필드명을 실제 이름으로 고친 뒤 다시 실행해
'스키마 기반 점검' 절이 오류 없이 나오면 Day 0 통과.
"""
import _bootstrap  # noqa: F401

import argparse

from nursurp.io.probe import inspect_clip
from nursurp.utils.cfg import load_yaml, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--schema", default="configs/schema.yaml")
    ap.add_argument("--report", default="reports/day0_probe.md")
    a = ap.parse_args()
    sch = load_yaml(resolve(a.schema))
    parts = [inspect_clip(c, sch) for c in a.clips]
    text = "\n\n".join(parts)
    print(text)
    rep = resolve(a.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    with open(rep, "a", encoding="utf-8") as f:
        f.write("# 클립 점검\n\n" + text + "\n\n")


if __name__ == "__main__":
    main()
