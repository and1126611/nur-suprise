"""S13 확인 2: 약한 라벨 양성 클립의 근거 문장을 뽑아 사람이 정밀도를 확인할 CSV 를 만든다.

  python scripts/34_v2_weak_review.py
출력: data/runs/surprise_v2/weak_review.csv  (verdict 열: 1 = 실제로 도로 이용자의 예상 밖 행동, 0 = 아님, ? = 판단 불가)
Surprise 점수는 넣지 않는다.
"""
import _bootstrap  # noqa: F401
import pandas as pd, yaml
from nursurp.utils.cfg import load_config
from nursurp.v2.clipfeat import road_user_texts, compile_weak, weak_match
from nursurp.v2.bench import WEAK_GROUPS, OUT


def main():
    v = load_config("configs/surprise_v2.yaml")["v2"]; w = v["weak"]
    kw = yaml.safe_load(open("configs/keywords.yaml"))
    kw = kw.get("groups", kw)
    comp = compile_weak({g: kw[g] for g in w["positive_groups"] if g in kw}, w["extra"])
    c = pd.read_parquet(OUT / "clip_table.parquet")
    pos = c[c.e3].sort_values("clip_token")
    rows = []
    for r in pos.itertuples():
        texts = [t for t in road_user_texts(r.clip_dir, w["components"], w["fields"]) if t and t.strip()]
        hits = []
        for g, pat in comp.items():
            for t in texts:
                m = weak_match(pat, t)
                if m:
                    i = m.start(); hits.append((g, m.group(0), t[max(0, i - 120): i + 160].replace("\n", " ")))
                    break
        g0 = hits[0] if hits else ("", "", "")
        rows.append({"clip_token": r.clip_token, "city": r.city, "groups": ";".join(h[0] for h in hits),
                     "phrase": g0[1], "context": g0[2], "verdict": "", "note": ""})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "weak_review.csv", index=False)
    print(len(out), "rows →", OUT / "weak_review.csv")
    print(out.groups.str.split(";").explode().value_counts().to_string())


if __name__ == "__main__":
    main()
