"""합성 데이터 생성 (데이터 접근 전 파이프라인 리허설용).

  python scripts/00c_make_synth.py --root data/raw/synth --n 120
  이후 모든 스크립트에 --config configs/demo.yaml 을 주면 합성 데이터로 끝까지 돈다.
"""
import _bootstrap  # noqa: F401

import argparse

from nursurp.io.synth import write_synth_dataset
from nursurp.utils.cfg import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/synth")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ps = write_synth_dataset(resolve(a.root), a.n, a.seed)
    print(f"{len(ps)} clips → {resolve(a.root)}")


if __name__ == "__main__":
    main()
