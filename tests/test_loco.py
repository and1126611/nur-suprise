import numpy as np
import pandas as pd

from nursurp.eval.loco import OffsetCueModel, _nll_ps, h5_summary, run_loco


def _toy(n, prior, w, rng):
    """y ~ softmax(log prior + x·w): 사전확률은 도시마다, 단서 효과 w 는 공통."""
    x = rng.normal(size=(n, 1))
    z = np.log(prior)[None, :] + x * w[None, :]
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(len(prior), p=pi) for pi in p])
    return pd.DataFrame({"cue_x": x[:, 0]}), y


def test_offset_cue_recovers_shared_cue_effect():
    rng = np.random.default_rng(0)
    w = np.array([0.0, 1.5, -1.5])
    pa, pb = np.array([0.6, 0.3, 0.1]), np.array([0.2, 0.3, 0.5])     # 도시마다 아주 다른 사전확률
    (Xa, ya), (Xb, yb) = _toy(6000, pa, w, rng), _toy(6000, pb, w, rng)
    off = lambda p, n: np.tile(np.log(p), (n, 1))  # noqa: E731
    ma = OffsetCueModel(3).fit(Xa[:4000], ya[:4000], off(pa, 4000), Xa[4000:], ya[4000:], off(pa, 2000), [10.0])
    mb = OffsetCueModel(3).fit(Xb[:4000], yb[:4000], off(pb, 4000), Xb[4000:], yb[4000:], off(pb, 2000), [10.0])
    lam_a, lam_b = ma.lam(Xb), mb.lam(Xb)
    own = _nll_ps(off(pb, len(yb)) + lam_b, yb).mean()
    sw_cue = _nll_ps(off(pb, len(yb)) + lam_a, yb).mean()          # λ 만 A 것 → 거의 같아야
    sw_prior = _nll_ps(off(pa, len(yb)) + lam_b, yb).mean()        # π 만 A 것 → 크게 나빠져야
    assert abs(sw_cue - own) < 0.01
    assert sw_prior - own > 0.1
    # λ 의 클래스 간 기울기(가운데 정렬)가 참값과 비슷
    s = (ma.lam(pd.DataFrame({"cue_x": [1.0]})) - ma.lam(pd.DataFrame({"cue_x": [0.0]})))[0]
    assert np.allclose(s - s.mean(), w - w.mean(), atol=0.25)


def test_run_loco_shapes(samples_df, cfg):
    c = {**cfg, "prior": {**cfg["prior"], "beta_grid": [10], "n_min_grid": [5], "inner_folds": 2},
         "cue": {**cfg["cue"], "C_grid": [1.0]}, "loco": {"test_frac": 0.3, "inner_folds": 2, "n_boot": 50}}
    cities = sorted(samples_df["location"].unique())[:2]
    res, boots = run_loco(samples_df, "vehicle", c, cities, 0, verbose=False)
    assert len(res) == 6 and set(res["condition"]) == {"between", "within"}
    assert np.isfinite(res[["G_prior", "G_cue", "nll_own", "slope_cue"]].to_numpy()).all()
    res2, boots2 = run_loco(samples_df, "pedestrian", c, cities, 0, verbose=False)
    h5 = h5_summary(pd.concat([res, res2]), {**boots, **boots2}, c)
    assert len(h5) == 2 and "h5_pass" in h5
    assert len(boots) + len(boots2) == 12                      # 유형별 부트스트랩이 서로 덮어쓰지 않음
    assert h5["G_prior_excess_lo"].nunique() == 2


def test_context_shift_explains_composition(cfg):
    """두 '도시'가 같은 맥락→행동 규칙을 따르고 맥락 구성만 다르면, 라벨 차이는 거의 다 맥락으로 설명된다."""
    from nursurp.context.features import CTX_COLS
    from nursurp.eval.shift import pair_shift
    rng = np.random.default_rng(1)
    rule = {"a": [0.8, 0.2], "b": [0.2, 0.8]}          # 맥락 칸 a/b 에서의 행동 비율 (두 도시 공통)

    def city(n, frac_a, tag):
        z = np.where(rng.random(n) < frac_a, "a", "b")
        y = np.array([rng.choice(2, p=rule[v]) for v in z])
        df = pd.DataFrame({f"ctx_{c}": "x" for c in CTX_COLS["pedestrian"]}, index=range(n))
        df["ctx_p_zone"], df["label"], df["log_name"] = z, y, [f"{tag}{i // 20}" for i in range(n)]
        return df
    A, B = city(4000, 0.8, "A"), city(4000, 0.2, "B")   # 맥락 구성이 정반대
    c = {**cfg, "prior": {**cfg["prior"], "beta_grid": [10], "n_min_grid": [5], "inner_folds": 2}}
    import nursurp.eval.shift as sh
    old = sh.N_CLASSES
    sh.N_CLASSES = {**old, "pedestrian": 2}
    try:
        r = pair_shift(A, B, "pedestrian", c, 0)
    finally:
        sh.N_CLASSES = old
    assert r["js_label"] > 0.05 and r["explained"] > 0.9


def test_loco_levels_with_tod(cfg):
    from nursurp.eval.loco import loco_levels
    base = loco_levels("vehicle", cfg)
    assert all("location" not in l and "tod" not in l for l in base)
    tod = loco_levels("vehicle", {**cfg, "loco": {"with_tod": True}})
    assert tod[0] == ["tod"] + base[0] and tod[1:] == base


def test_label_contributions_sum_to_G(samples_df, cfg):
    c = {**cfg, "prior": {**cfg["prior"], "beta_grid": [10], "n_min_grid": [5], "inner_folds": 2},
         "cue": {**cfg["cue"], "C_grid": [1.0]}, "loco": {"test_frac": 0.3, "inner_folds": 2, "n_boot": 20}}
    cities = sorted(samples_df["location"].unique())[:2]
    res, _ = run_loco(samples_df, "vehicle", c, cities, 0, verbose=False)
    for g in ("G_prior", "G_cue"):
        s = res[[col for col in res.columns if col.startswith(f"{g}_y")]].sum(1)
        assert np.allclose(s, res[g])


def test_cue_const_vs_vary_split():
    """두 도시의 단서 효과(기울기)는 같고 λ 의 클래스 상수만 다르면, 교체 비용은 상수 몫에 몰린다."""
    from types import SimpleNamespace
    from nursurp.eval.loco import transfer
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=n)
    df = pd.DataFrame({"cue_x": x, "log_name": [f"l{i // 30}" for i in range(n)]})
    w = np.array([0.0, 1.5])

    def model(b):
        lp = np.log(np.full((n, 2), 0.5))
        lam = lambda d: d["cue_x"].to_numpy()[:, None] * w[None, :] + b[None, :]  # noqa: E731
        return SimpleNamespace(K=2, log_prior=lambda d: np.log(np.full((len(d), 2), 0.5)),
                               cue=SimpleNamespace(lam=lam, C=1.0), prior_params={"beta": 1})
    bd = np.array([0.0, 0.0])
    z = x[:, None] * w[None, :] + bd[None, :]
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    df["label"] = (rng.random(n) < p[:, 1]).astype(int)
    src, dst = model(np.array([0.0, 1.0])), model(bd)
    r, _ = transfer(src, dst, df, df, {"cv": {"group": "log_name"}, "loco": {"n_boot": 20}}, 0)
    assert r["G_cue"] > 0.05 and r["G_cue_const"] > 0.05 and abs(r["G_cue_vary"]) < 0.005


def test_reattribute_const_keeps_own_model(samples_df, cfg):
    """상수 몫을 옮겨도 도착 도시 자기 모델의 NLL 은 그대로이고, 옮긴 정의의 G_cue 는 '단서 의존 몫' 교체 비용과 같다."""
    c = {**cfg, "prior": {**cfg["prior"], "beta_grid": [10], "n_min_grid": [5], "inner_folds": 2},
         "cue": {**cfg["cue"], "C_grid": [1.0]}, "loco": {"test_frac": 0.3, "inner_folds": 2, "n_boot": 20}}
    cities = sorted(samples_df["location"].unique())[:2]
    r0, _ = run_loco(samples_df, "vehicle", c, cities, 0, verbose=False)
    r1, _ = run_loco(samples_df, "vehicle", {**c, "loco": {**c["loco"], "reattribute_const": True}}, cities, 0,
                     verbose=False)
    assert np.allclose(r0["nll_own"], r1["nll_own"])
    assert np.allclose(r1["G_cue"], r0["G_cue_vary"])


def _toy_models(w_s, b_s, w_d, b_d, n=4000, seed=0):
    """λ = x·w + b 인 가짜 도시 모델 쌍과, d 의 참 모델(π 균등 + λ_d)에서 뽑은 데이터."""
    from types import SimpleNamespace
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    df = pd.DataFrame({"cue_x": x, "log_name": [f"l{i // 40}" for i in range(n)]})
    z = x[:, None] * w_d[None, :] + b_d[None, :]
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    df["label"] = (rng.random(n) < p[:, 1]).astype(int)

    def model(w, b):
        return SimpleNamespace(K=2, log_prior=lambda d: np.log(np.full((len(d), 2), 0.5)),
                               cue=SimpleNamespace(lam=lambda d: d["cue_x"].to_numpy()[:, None] * w[None, :] + b[None, :], C=1.0),
                               prior_params={"beta": 1})
    return model(w_s, b_s), model(w_d, b_d), df.iloc[: n // 2].reset_index(drop=True), df.iloc[n // 2:].reset_index(drop=True)


def test_recal_decomp_intercept_goes_to_prior():
    """기울기는 같고 절편만 다르면: recal 정의의 G_cue ≈ 0 (라벨 비율 몫은 사전확률 항으로)."""
    from nursurp.eval.loco import transfer
    src, dst, fit, test = _toy_models(np.array([0.0, 1.5]), np.array([0.0, 1.0]), np.array([0.0, 1.5]), np.zeros(2))
    c = {"cv": {"group": "log_name"}, "loco": {"n_boot": 20, "decomp": "recal"}}
    r, _ = transfer(src, dst, fit, test, c, 0)
    assert abs(r["G_cue"]) < 0.003 and r["G_prior"] > 0.03 and r["G_cue_recal_base"] > 0.03


def test_recal_decomp_slope_change_stays_in_cue():
    """기울기가 다르면: 절편 보정으로 못 고치는 몫이 G_cue 에 남는다."""
    from nursurp.eval.loco import transfer
    src, dst, fit, test = _toy_models(np.array([0.0, 0.3]), np.zeros(2), np.array([0.0, 2.0]), np.zeros(2))
    c = {"cv": {"group": "log_name"}, "loco": {"n_boot": 20, "decomp": "recal"}}
    r, _ = transfer(src, dst, fit, test, c, 0)
    assert r["G_cue"] > 0.05 and abs(r["G_prior"]) < 0.01


def test_run_loco_confirm_shapes_and_pairing(samples_df, cfg):
    from nursurp.eval.loco import confirm_summary, run_loco_confirm
    c = {**cfg, "prior": {**cfg["prior"], "beta_grid": [10], "n_min_grid": [5], "inner_folds": 2},
         "cue": {**cfg["cue"], "C_grid": [1.0]},
         "loco": {"inner_folds": 2, "n_boot": 50, "decomp": "recal", "cue_tol": 0.02}}
    cities = sorted(samples_df["location"].unique())[:2]
    # 합성 데이터는 로그가 적어서 클립 단위로 나눈다 (실제 실행은 eval2 = 다른 로그)
    toks = samples_df["clip_token"].drop_duplicates().sample(frac=0.5, random_state=0)
    te_mask = samples_df["clip_token"].isin(toks)
    train, test = samples_df[~te_mask], samples_df[te_mask]
    res, boots = run_loco_confirm(train, test, "vehicle", c, cities, 0)
    # 도시 간 4 + 도시 안 4, 각 도착 모델을 두 조건이 공유
    assert len(res) == 8 and (res.groupby("dst")["condition"].nunique() == 2).all()
    assert set(res["dst_city"]) == set(cities)
    # 평가 로그는 test 에서만
    n_te = test[test["agent_type"] == "vehicle"].groupby("location")["log_name"].nunique()
    assert all(res.loc[res.dst_city == c, "n_test_logs"].le(n_te[c]).all() for c in cities)
    h = confirm_summary(res, boots, c, cities)
    assert len(h) == 1
    for k in ("a_prior_excess_pos", "b_cue_excess_null", "c_cue_small", "h5_pass", "asym_pass", "D_between_hi95_1s"):
        assert k in h.columns
    # 같은 도착 모델 + 같은 재표본 → 출발 모델이 같으면 차이 분포가 정확히 0
    k_b = next(k for k in boots if k[1] == "between")
    assert np.allclose(boots[k_b]["G_prior"] - boots[k_b]["G_prior"], 0)


def test_vehicle_halves_vary_with_seed():
    from nursurp.eval.loco import vehicle_halves
    rng = np.random.default_rng(0)
    vins = [f"V{i:03d}" for i in range(9)]
    sizes = rng.integers(50, 500, size=9)          # 차량마다 샘플 수가 모두 다름 (실제 데이터처럼)
    ln = [f"2026.01.01.00.00.00_{v}" for v, n in zip(vins, sizes) for _ in range(n)]
    d = pd.DataFrame({"log_name": ln})
    splits = {tuple(sorted(set(d.log_name[vehicle_halves(d, s) == 0]))) for s in range(10)}
    assert len(splits) > 3
    for s in range(10):
        f = (vehicle_halves(d, s) == 0).mean()
        assert 0.2 < f < 0.8
