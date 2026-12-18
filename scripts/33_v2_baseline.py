"""Surprise v2 Day 1: v1·무작위·근접도 기준선을 공통 잣대(D1, D2, E2, E3)로 계산.

  python scripts/33_v2_baseline.py
출력: data/runs/surprise_v2/baseline.csv, clip_table.parquet, sample_table.parquet
"""
import _bootstrap  # noqa: F401
import warnings
import pandas as pd
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import load_tables, v1_baselines, BASELINES, OUT
from nursurp.v2.metrics import bootstrap

warnings.filterwarnings("ignore")


def main():
    v = load_config("configs/surprise_v2.yaml")["v2"]
    clips, smp = load_tables()
    c = v1_baselines(clips, smp, v["seed"])
    c.to_parquet(OUT / "clip_table.parquet"); smp.to_parquet(OUT / "sample_table.parquet")
    print(f"클립 {len(c)}  샘플 {len(smp)}  E1 사건 클립 {(c.e1 > 0).mean():.3f}  "
          f"E2 {c.e2.mean():.3f} (n={c.e2.notna().sum()})  E3 {c.e3.mean():.3f}")
    rows = []
    for split in ["select", "check"]:
        d = c[c.part == split].reset_index(drop=True)
        r = bootstrap(d, BASELINES, v["top_frac"], v["n_boot"], v["seed"])
        r["part"] = split
        rows.append(r.drop(columns="_boot"))
    out = pd.concat(rows)
    out.to_csv(OUT / "baseline.csv", index=False)
    for split, g in out.groupby("part", sort=False):
        print(f"\n== {split}")
        t = g.assign(v=g.apply(lambda r: f"{r.est:.2f} [{r.lo:.2f},{r.hi:.2f}]", axis=1))
        print(t.pivot(index="score", columns="metric", values="v").loc[BASELINES].to_string())


if __name__ == "__main__":
    main()
