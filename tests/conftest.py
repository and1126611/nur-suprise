import numpy as np
import pytest

from nursurp.context.map_query import MapQuery
from nursurp.io.loader import load_clip, load_map
from nursurp.io.synth import build_map, write_synth_dataset
from nursurp.utils.cfg import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config(overrides={"paths": {"schema": "configs/schema_synth.yaml"}})   # 합성 픽스처용 스키마


@pytest.fixture(scope="session")
def synth_clips(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    return write_synth_dataset(root, n_clips=4, seed=3)


@pytest.fixture(scope="session")
def clip(synth_clips, cfg):
    return load_clip(synth_clips[0], cfg["schema"])


@pytest.fixture(scope="session")
def map_fixture(cfg):
    return MapQuery(load_map(build_map(), cfg["schema"]["map"]), raster_res=0.25)


@pytest.fixture(scope="session")
def samples_df(synth_clips, cfg):
    """합성 클립 4개에서 만든 샘플 표 (fold = 로그 단위)."""
    import pandas as pd
    from nursurp.folds import assign_folds
    from nursurp.samples import build_clip_samples
    from nursurp.io.synth import write_synth_dataset as w
    import tempfile
    root = tempfile.mkdtemp()
    paths = w(root, n_clips=24, seed=11)
    dfs = [build_clip_samples(load_clip(p, cfg["schema"], with_reasoning=False), cfg)[0] for p in paths]
    s = pd.concat(dfs, ignore_index=True)
    s["fold"] = assign_folds(s["log_name"], 3, 0)
    return s


@pytest.fixture
def rng():
    return np.random.default_rng(0)
