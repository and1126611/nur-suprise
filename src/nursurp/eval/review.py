"""블라인드 검토 풀 생성과 결과 결합 (설계서 9.3).

1) blind_pool(): 방법별 top-k 합집합을 섞고 review_id 부여. 방법 매핑(blind_key)은 따로 저장.
2) 검토자는 review.csv 의 verdict/category/key_agent/ego_relevant/note 를 채운다.
3) unblind(): review.csv + blind_key → clip_token 별 verdict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ["맥락 위반", "기만 단서", "희귀 행동", "복합 상호작용", "주석·추적 오류", "기타"]
REVIEW_COLS = ["review_id", "verdict", "category", "key_agent", "ego_relevant", "note"]


def blind_pool(clips: pd.DataFrame, methods: list[str], k: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """반환: (review 템플릿, blind_key). blind_key 는 검토가 끝날 때까지 열지 않는다."""
    review, key = blind_pool_strata({"all": clips}, methods, k, seed)
    return review, key.drop(columns="stratum")


def blind_pool_strata(strata: dict[str, pd.DataFrame], methods: list[str], k: int, seed: int
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """층(예: 유형)마다 방법별 top-k 를 뽑아 합집합 하나로 섞는다. 두 층에 모두 뽑힌 클립은 한 번만 검토.
    blind_key 열: clip_token, method, stratum, review_id."""
    members = []
    for st, clips in strata.items():
        for m in methods:
            top = clips.sort_values(f"rank_{m}").head(k)
            members += [(c, m, st) for c in top["clip_token"]]
    key = pd.DataFrame(members, columns=["clip_token", "method", "stratum"])
    uniq = key["clip_token"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    rid = pd.Series(np.arange(1, len(uniq) + 1), index=uniq[perm])
    key["review_id"] = key["clip_token"].map(rid).astype(int)
    review = pd.DataFrame({"review_id": np.arange(1, len(uniq) + 1)})
    for c in REVIEW_COLS[1:]:
        review[c] = ""
    return review, key.sort_values(["review_id", "stratum", "method"]).reset_index(drop=True)


def unblind(review: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """clip_token 별 검토 결과."""
    r = review.copy()
    r["verdict"] = pd.to_numeric(r["verdict"], errors="coerce")
    if r["verdict"].isna().any():
        missing = r.loc[r["verdict"].isna(), "review_id"].tolist()[:10]
        raise ValueError(f"verdict 미기입 review_id: {missing} …")
    tok = key.drop_duplicates("review_id").set_index("review_id")["clip_token"]
    r["clip_token"] = r["review_id"].map(tok)
    return r.set_index("clip_token")


def tag_agreement(top_clips: pd.DataFrame, reviewed: pd.DataFrame) -> dict:
    """H3: 사분면 태그 ↔ 검토 category 일치율 (context_violation↔맥락 위반, deceptive_cue↔기만 단서)."""
    mp = {"context_violation": "맥락 위반", "deceptive_cue": "기만 단서"}
    t = top_clips.set_index("clip_token")
    m = t["arg_quadrant"].isin(mp.keys())
    sub = t[m].join(reviewed[["category"]], how="inner")
    if sub.empty:
        return {"n": 0, "agreement": float("nan")}
    agree = (sub["arg_quadrant"].map(mp) == sub["category"]).mean()
    return {"n": int(len(sub)), "agreement": float(agree)}
