"""5단계 사후 민감도 분석: 정적 객체 충돌을 빼고(차량·보행자 충돌만) NPS 를 다시 계산.

  python scripts/12b_nps_sensitivity.py --run main
결과를 본 뒤 추가한 분석이다 (사후). 12_nps_eval.py 의 nps_results.parquet 만 읽고 플래너는 다시 돌리지 않는다.
NPS = s_collision · s_driveable · (0.3 진행 + 0.2 승차감 + 0.5 사람 유사도)  (devkit 기본 가중치)
정적 객체 책임 충돌은 s_collision = 0.5 로 기록된다 (차량·보행자 충돌은 0). 여기서는 0.5 를 1 로 바꾼다.
산출물: data/runs/<run>/nps_sensitivity_summary.csv, nps_sensitivity_paired.csv
"""
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd

from nursurp.utils.cli import base_parser, setup

W = {"s_progress": 0.3, "s_comfort": 0.2, "s_human": 0.5}
SUR = ["sur_cue", "sur_prior", "sur_js", "sur_cue_veh", "sur_cue_ped"]


def agent_only(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    wsum = sum(d[k] * w for k, w in W.items()) / sum(W.values())
    recon = d["s_collision"] * d["s_driveable"] * wsum
    assert np.allclose(recon, d["planning_score"], atol=1e-9), "NPS 재구성이 devkit 값과 다릅니다"
    d["s_collision_agent"] = np.where(d["collision_target"] == "static", 1.0, d["s_collision"])
    d["nps_agent"] = d["s_collision_agent"] * d["s_driveable"] * wsum
    return d


def boot(x: np.ndarray, rng, n: int):
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def main():
    a = base_parser(__doc__).parse_args()
    cfg, keys, run_dir = setup(a)
    n_boot = cfg["planning"]["n_boot"]
    df = pd.read_parquet(cfg_run(cfg, a.run) / "nps_results.parquet")
    d = agent_only(df[df["error"].isna()])
    # 기준 플래너가 정적 충돌을 낸 클립 (콘 클립)
    st = d[d["variant"] == "base"].set_index("clip_token")["collision_target"].eq("static")
    d["base_static"] = d["clip_token"].map(st)

    summ = d.groupby(["city", "variant"]).agg(n=("clip_token", "size"), nps=("planning_score", "mean"),
                                               nps_agent=("nps_agent", "mean"),
                                               agent_fault=("s_collision_agent", lambda x: float((x < 1).mean())),
                                               static_fault=("collision_target", lambda x: float((x == "static").mean()))
                                               ).reset_index()
    summ.to_csv(run_dir / "nps_sensitivity_summary.csv", index=False)

    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for city, g in d.groupby("city"):
        for metric in ("planning_score", "nps_agent"):
            w = g.pivot_table(index="clip_token", columns="variant", values=metric)
            bs_flag = st.reindex(w.index).fillna(False)
            for subset, mask in (("all", np.ones(len(w), bool)), ("base_static", bs_flag.to_numpy()),
                                 ("no_base_static", ~bs_flag.to_numpy())):
                ww = w[mask]
                for v in SUR + ["random_ctrl"]:
                    for ref in ("base", "random_ctrl"):
                        if v == ref:
                            continue
                        m, lo, hi = boot((ww[v] - ww[ref]).to_numpy(), rng, n_boot)
                        rows.append({"city": city, "metric": metric, "subset": subset, "n_clips": len(ww),
                                     "variant": v, "ref": ref, "delta": m, "ci_lo": lo, "ci_hi": hi})
    pr = pd.DataFrame(rows)
    pr.to_csv(run_dir / "nps_sensitivity_paired.csv", index=False)

    pd.set_option("display.width", 220)
    print(summ.round(4).to_string(index=False))
    show = pr[(pr["ref"] == "random_ctrl") | ((pr["variant"] == "random_ctrl") & (pr["ref"] == "base"))]
    for (city, subset), g in show.groupby(["city", "subset"], sort=False):
        print(f"\n[{city} · {subset} · 클립 {g['n_clips'].iloc[0]}]")
        t = g.pivot_table(index=["variant", "ref"], columns="metric", values=["delta", "ci_lo", "ci_hi"])
        for (v, ref), r in t.iterrows():
            f = lambda m: f"{r[('delta', m)]:+.4f} [{r[('ci_lo', m)]:+.4f}, {r[('ci_hi', m)]:+.4f}]"
            print(f"  {v:12s} − {ref:11s}  NPS {f('planning_score')}   정적 제외 {f('nps_agent')}")


def cfg_run(cfg, run):
    from nursurp.utils.cfg import resolve
    return resolve(cfg["paths"]["runs_root"]) / run


if __name__ == "__main__":
    main()
