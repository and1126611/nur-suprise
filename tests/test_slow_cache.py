"""실제 캐시(data/cache)에 대한 통합 테스트. `pytest -m slow` 로 실행.

configs/default.yaml 로 02·04·05 단계를 돌린 뒤에 의미가 있다. 캐시가 없으면 skip.
"""
import numpy as np
import pytest

from nursurp.utils.cache import exists, read_table
from nursurp.utils.cfg import load_config
from nursurp.utils.cli import stage_keys, stage_path

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real():
    cfg = load_config(overrides={"paths": {"schema": "configs/schema_synth.yaml"}})
    keys = stage_keys(cfg)
    p = stage_path(cfg, "samples", keys["samples"], "samples.parquet")
    if not exists(p):
        pytest.skip("samples 캐시 없음 (scripts/02_build_samples.py 먼저)")
    return cfg, keys, read_table(p)


def test_real_label_distribution_not_degenerate(real):
    _, _, s = real
    for at, g in s.groupby("agent_type"):
        frac = g["label"].value_counts(normalize=True)
        assert frac.max() < 0.95, f"{at}: 한 클래스가 95% 이상"


def test_real_folds_by_log(real):
    _, _, s = real
    assert (s.groupby("log_name")["fold"].nunique() == 1).all()


def test_real_prior_probs_valid(real):
    cfg, keys, _ = real
    p = stage_path(cfg, "prior", keys["prior"], "prior_probs.parquet")
    if not exists(p):
        pytest.skip("prior 캐시 없음")
    pr = read_table(p)
    for at, g in pr.groupby("agent_type"):
        P = g.filter(regex=r"^p_\d+$").dropna(axis=1).to_numpy()
        assert np.allclose(P.sum(1), 1, atol=1e-5)


def test_real_cue_probs_valid(real):
    cfg, keys, _ = real
    p = stage_path(cfg, "cue", keys["cue"], "cue_probs.parquet")
    if not exists(p):
        pytest.skip("cue 캐시 없음")
    cu = read_table(p)
    for at, g in cu.groupby("agent_type"):
        P = g.filter(regex=r"^p_\d+$").dropna(axis=1).to_numpy()
        assert np.allclose(P.sum(1), 1, atol=1e-5) and (g["temperature"] > 0).all()
