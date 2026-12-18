"""설정 로딩·해시."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_update(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """configs/default.yaml + (선택) 다른 yaml + overrides. schema·keywords 경로도 함께 로딩."""
    cfg = load_yaml(ROOT / "configs" / "default.yaml")
    if path and Path(path).resolve() != (ROOT / "configs" / "default.yaml").resolve():
        cfg = deep_update(cfg, load_yaml(path))
    cfg = deep_update(cfg, overrides or {})
    cfg["schema"] = load_yaml(resolve(cfg["paths"]["schema"]))
    return cfg


def resolve(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def cfg_hash(*sections: object) -> str:
    """설정 섹션들의 SHA1 앞 10자. 캐시 키로 사용."""
    s = json.dumps(sections, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"
