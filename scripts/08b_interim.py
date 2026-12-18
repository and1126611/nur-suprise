"""블라인드 검토 중간 분석: 지금까지 판정한 클립만으로 방법별 precision (집계값만).

  python scripts/08b_interim.py --run main            # tag 기본값: <날짜>_n<판정 수>
  python scripts/08b_interim.py --run main --tag t1

- review.csv 를 interim/<tag>/review_snapshot.csv 로 고정하고 SHA256 을 남긴다.
- 스냅샷에서 판정된 행은 이후 잠긴다 (07b 검토 화면에서 수정 불가, 08 최종 분석이 변경 여부 확인).
- 클립별 방법 매핑은 쓰지 않는다 → 남은 클립은 블라인드 그대로 이어서 검토할 수 있다.
- 결과는 '중간' 이다. H2·H3 확정 판정은 188개 검토 후 08_eval.py 로 한다.
"""
import _bootstrap  # noqa: F401

import datetime as dt
import hashlib
import json
import shutil

import pandas as pd

from nursurp.eval.baselines import METHODS
from nursurp.eval.interim import SNAP_NAME, interim_table, unblind_partial
from nursurp.eval.review import tag_agreement
from nursurp.utils.cache import read_table
from nursurp.utils.cli import base_parser, setup, stage_path


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    cfg, keys, run_dir = setup(a)
    review = pd.read_csv(run_dir / "review.csv")
    n_done = int(pd.to_numeric(review["verdict"], errors="coerce").notna().sum())
    if n_done == 0:
        raise SystemExit("판정된 클립이 없습니다.")
    tag = a.tag or f"{dt.date.today():%Y%m%d}_n{n_done}"
    out = run_dir / "interim" / tag
    if out.exists():
        raise SystemExit(f"{out} 가 이미 있습니다 (다른 --tag 사용).")
    out.mkdir(parents=True)
    shutil.copy2(run_dir / "review.csv", out / SNAP_NAME)
    sha = hashlib.sha256((out / SNAP_NAME).read_bytes()).hexdigest()
    (out / "SHA256SUMS").write_text(f"{sha}  {SNAP_NAME}\n")

    key = read_table(run_dir / "_blind_key.parquet")
    rv = unblind_partial(review, key)
    k = cfg["eval"]["k_per_type"] if cfg["eval"].get("stratify_by_type") else cfg["eval"]["k"]
    ev = cfg["eval"]
    if cfg["eval"].get("stratify_by_type"):
        bt = read_table(stage_path(cfg, "score", keys["score"], "clip_scores_by_type.parquet"))
        strata = {st: g for st, g in bt.groupby("stratum")}
    else:
        strata = {"all": read_table(stage_path(cfg, "score", keys["score"], "clip_scores.parquet"))}
    tabs, summ = [], {"tag": tag, "created": dt.datetime.now().isoformat(timespec="seconds"),
                      "n_reviewed": n_done, "n_pool": len(review), "k": k, "snapshot_sha256": sha,
                      "status": "interim (확정 아님)", "strata": {}}
    for st, g in strata.items():
        t = interim_table(g, rv, METHODS, k, ev["n_boot"], ev["ci"], cfg["seed"]).assign(stratum=st)
        tabs.append(t)
        top = g.sort_values("rank_js").head(k)
        ti = t.set_index("method")
        summ["strata"][st] = {
            "js_minus_random_strict": float(ti.loc["js", "p_strict"] - ti.loc["random_0", "p_strict"]),
            "js_minus_cue_nll_strict": float(ti.loc["js", "p_strict"] - ti.loc["cue_nll", "p_strict"]),
            "H3_reviewed_only": tag_agreement(top[top["clip_token"].isin(rv.index)], rv),
        }
    tab = pd.concat(tabs, ignore_index=True)
    if len(strata) > 1:
        pooled = tab.groupby("method", sort=False)[["p_strict", "p_lenient"]].mean()
        summ["pooled_equal_weight"] = {
            "p_strict": pooled["p_strict"].to_dict(), "p_lenient": pooled["p_lenient"].to_dict(),
            "js_minus_random_strict": float(pooled.loc["js", "p_strict"] - pooled.loc["random_0", "p_strict"]),
            "js_minus_cue_nll_strict": float(pooled.loc["js", "p_strict"] - pooled.loc["cue_nll", "p_strict"]),
        }
    tab.to_csv(out / "interim_table.csv", index=False)
    (out / "interim_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(f"중간 분석 [{tag}] 판정 {n_done}/{len(review)} → {out}")
    cols = ["stratum", "method", "n_reviewed", "k", "p_strict", "wilson_lo", "wilson_hi", "p_lenient",
            "annot_error_rate", "js_minus_m_strict", "js_minus_m_strict_lo", "js_minus_m_strict_hi",
            "js_minus_m_lenient", "js_minus_m_lenient_lo", "js_minus_m_lenient_hi"]
    print(tab[cols].round(3).to_string(index=False))
    print(json.dumps({k2: v for k2, v in summ.items() if k2 in ("strata", "pooled_equal_weight")}, indent=1, ensure_ascii=False))
    print("스냅샷에서 판정된 행은 이제 잠깁니다. 남은 클립은 07b_review_ui.py 로 이어서 검토하세요.")


if __name__ == "__main__":
    main()
