"""롱테일 지도 L1: 결합 모델 P_joint 교차적합 (OOF).

  python scripts/39_longtail_joint.py
출력: data/runs/surprise_v2/longtail/joint_oof.parquet (sample_id, pj_*, pl_*), joint_nll.csv
"""
import _bootstrap  # noqa: F401
import numpy as np, pandas as pd
from nursurp.utils.cfg import load_config
from nursurp.v2.bench import OUT
from nursurp.v2 import formulas as F
from nursurp.v2 import longtail as LT


def main():
    p = load_config("configs/surprise_v2.yaml")["v2"]["longtail_map"]
    d = pd.read_parquet(OUT / "sample_table.parquet")
    cue = pd.read_parquet("data/cache/cue/49464a1d72/cue_probs.parquet")
    d = F.attach_probs(d, pd.read_parquet("data/cache/prior/8ab09afbe7/prior_probs.parquet"), cue)
    d = d.merge(cue[cue.model_fold >= 0][["sample_id", "model_fold"]], on="sample_id", how="left")
    assert d.model_fold.notna().all() and d.pc_0.notna().all()
    J = LT.joint_oof(d, "model_fold", p["joint"]["C"])
    o = OUT / "longtail"; o.mkdir(parents=True, exist_ok=True)
    pd.concat([d[["sample_id"]], J], axis=1).to_parquet(o / "joint_oof.parquet", index=False)
    y = d.label.to_numpy(int)
    rows = []
    for t in ["vehicle", "pedestrian"]:
        m = (d.agent_type == t).to_numpy()
        r = {"agent_type": t, "n": int(m.sum())}
        for nm, pre in [("prior", "pp"), ("cue", "pc"), ("pool", "pl"), ("joint", "pj")]:
            src = d if pre in ("pp", "pc") else J
            r[nm] = LT.nll(LT._P(src[m], pre), y[m]).mean()
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(o / "joint_nll.csv", index=False)
    print("평균 NLL (OOF, nats)\n" + t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
