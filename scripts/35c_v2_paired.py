"""짝 비교: Surprise × 관련성 가중 vs 같은 가중치만 (S2 의 순 기여 = Surprise 가 근접도 위에 더하는 정보).

  python scripts/35c_v2_paired.py
"""
import _bootstrap  # noqa: F401
import warnings
import pandas as pd
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import OUT
from nursurp.v2 import formulas as F
from nursurp.v2.metrics import bootstrap, diff_ci

warnings.filterwarnings("ignore")


def main():
    v = load_config("configs/surprise_v2.yaml")["v2"]
    c = pd.read_parquet(OUT / "clip_table.parquet").set_index("clip_token")
    d = pd.read_parquet(OUT / "sample_table.parquet")
    d = F.attach_probs(d, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"),
                       pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet"))
    w = F.rel_weight(d, 10.0)
    S = pd.DataFrame({
        "one|W10": F.clip_score(d, w, "max"),
        "cue_nll|W10": F.clip_score(d, F.type_pct(d, F.sample_signal(d, "cue_nll")) * w, "max"),
        "excess|W10": F.clip_score(d, F.type_pct(d, F.sample_signal(d, "excess")) * w, "max"),
        "js|W10": F.clip_score(d, F.type_pct(d, F.sample_signal(d, "js")) * w, "max"),
        "cue_nll|R|W10": F.clip_score(d, F.sample_score(d, "cue_nll", True, True, 10.0), "max"),
        "cue_nll|W10|sidak": F.clip_score(d, F.type_pct(d, F.sample_signal(d, "cue_nll")) * w, "sidak"),
    })
    c = c.join(S)
    for k in S.columns:
        c[k] = c[k].fillna(c[k].min())
    out = []
    for part in ["select", "check"]:
        x = c[c.part == part].reset_index()
        r = bootstrap(x, list(S.columns) + ["b_prox", "b_v1_js"], v["top_frac"], v["n_boot"], v["seed"])
        for a, b in [("cue_nll|W10", "one|W10"), ("excess|W10", "one|W10"), ("js|W10", "one|W10"),
                     ("cue_nll|R|W10", "cue_nll|W10"), ("cue_nll|W10|sidak", "cue_nll|W10"),
                     ("excess|W10", "cue_nll|W10"), ("one|W10", "b_prox"), ("cue_nll|W10", "b_v1_js")]:
            for m in ["D1_lift", "D2_pcorr", "E2_lift"]:
                e, lo, hi = diff_ci(r, a, b, m)
                out.append({"part": part, "a": a, "b": b, "metric": m, "diff": round(e, 3), "lo": round(lo, 3), "hi": round(hi, 3)})
    o = pd.DataFrame(out); o.to_csv(OUT / "paired.csv", index=False)
    o["v"] = o.apply(lambda q: f"{q['diff']:+.3f} [{q.lo:+.2f},{q.hi:+.2f}]", axis=1)
    print(o.pivot_table(index=["a", "b"], columns=["part", "metric"], values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
