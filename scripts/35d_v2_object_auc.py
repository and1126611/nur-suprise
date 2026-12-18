"""객체 단위 점검: t0 에 ego 근처(gap_now < 15 m)인 샘플 중, 그 객체가 이후 3초 안에 E1 사건을 일으키는지를
샘플 점수로 가려내는 AUC. 클립 안 객체 수·근접도의 영향을 줄인 비교. 로그 부트스트랩 구간.

  python scripts/35d_v2_object_auc.py
"""
import _bootstrap  # noqa: F401
import warnings
import numpy as np, pandas as pd
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import OUT
from nursurp.v2 import formulas as F
from nursurp.v2.metrics import auc

warnings.filterwarnings("ignore")


def main():
    v = load_config("configs/surprise_v2.yaml")["v2"]
    d = pd.read_parquet(OUT / "sample_table.parquet")
    d = F.attach_probs(d, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"),
                       pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet"))
    w = F.rel_weight(d, 10.0)
    sc = {"w_only": w, "gap_now(−)": -d["gap_now"].to_numpy(float),
          "js": F.type_pct(d, F.sample_signal(d, "js")), "cue_nll": F.type_pct(d, F.sample_signal(d, "cue_nll")),
          "excess": F.type_pct(d, F.sample_signal(d, "excess")), "speed_var": F.type_pct(d, d["speed_var"].to_numpy(float))}
    sc["cue_nll×w"] = sc["cue_nll"] * w
    sc["js×w"] = sc["js"] * w
    near = (d["gap_now"] < 15).to_numpy()
    rng = np.random.default_rng(v["seed"])
    rows = []
    for part in ["select", "check"]:
        for at in ["all", "vehicle", "pedestrian"]:
            m = near & (d["part"] == part).to_numpy() & ((d["agent_type"] == at).to_numpy() if at != "all" else True)
            x = d[m]; y = x["e1C_obj"].fillna(0).to_numpy() > 0
            logs = x["log_name"].to_numpy(); u, inv = np.unique(logs, return_inverse=True)
            mem = [np.flatnonzero(inv == i) for i in range(len(u))]
            boots = {k: [] for k in sc}
            for _ in range(300):
                idx = np.concatenate([mem[i] for i in rng.integers(0, len(u), len(u))])
                for k in sc:
                    boots[k].append(auc(sc[k][m][idx], y[idx]))
            for k in sc:
                b = np.array(boots[k])
                rows.append({"part": part, "type": at, "n": int(m.sum()), "pos": int(y.sum()), "score": k,
                             "auc": round(auc(sc[k][m], y), 3), "lo": round(np.nanpercentile(b, 2.5), 3),
                             "hi": round(np.nanpercentile(b, 97.5), 3)})
    o = pd.DataFrame(rows); o.to_csv(OUT / "object_auc.csv", index=False)
    o["v"] = o.apply(lambda q: f"{q.auc:.3f} [{q.lo:.2f},{q.hi:.2f}]", axis=1)
    print(o.groupby(["part", "type"])[["n", "pos"]].first().to_string())
    print(o.pivot_table(index="score", columns=["part", "type"], values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
