"""스크립트 공통: 설정 로딩, 단계별 캐시 키, 실행 폴더."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from nursurp.utils.cfg import cfg_hash, git_rev, load_config, resolve


def base_parser(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="설정 덮어쓰기. 예: --set parallel.workers=4 data.n_clips_max=800")
    ap.add_argument("--run", default="main", help="data/runs/<run> 이름")
    return ap


def _parse_sets(items: list[str]) -> dict:
    out: dict = {}
    for it in items:
        k, v = it.split("=", 1)
        cur = out
        ks = k.split(".")
        for kk in ks[:-1]:
            cur = cur.setdefault(kk, {})
        cur[ks[-1]] = yaml.safe_load(v)
    return out


def setup(args) -> tuple[dict, dict, Path]:
    cfg = load_config(resolve(args.config), _parse_sets(args.set))
    keys = stage_keys(cfg)
    run_dir = resolve(cfg["paths"]["runs_root"]) / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    snap = {k: v for k, v in cfg.items() if k != "schema"}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(snap, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (run_dir / "meta.json").write_text(json.dumps({"git": git_rev(), "keys": keys}, indent=2), encoding="utf-8")
    return cfg, keys, run_dir


def stage_keys(cfg: dict) -> dict:
    from nursurp.labels.classes import CLASSES   # 클래스 정의가 바뀌면 샘플 캐시도 새로
    FETCH_ONLY = ("city_filter", "city_map_root", "exclude_logs_from", "city_quota")   # 받을 클립 선택용, 샘플 생성과 무관
    data = {k: v for k, v in cfg["data"].items() if k not in FETCH_ONLY}
    s = cfg_hash(data, cfg["sampling"], cfg["labels"], cfg["context"], cfg["schema"], cfg["paths"]["raw_root"],
                 CLASSES, cfg["cv"])   # fold 배정(cv)도 02 에서 samples.parquet 에 들어간다
    folds = cfg_hash(s, cfg["cv"], cfg["seed"])
    prior = cfg_hash(folds, cfg["prior"], cfg["labels"]["drop_ambiguous"])
    cue = cfg_hash(folds, cfg["cue"], cfg["labels"]["drop_ambiguous"])
    score = cfg_hash(prior, cue, cfg["score"])
    return {"samples": s, "folds": folds, "prior": prior, "cue": cue, "score": score}


def stage_path(cfg: dict, stage: str, key: str, name: str | None = None) -> Path:
    d = resolve(cfg["paths"]["cache_root"]) / stage / key
    return d / name if name else d
