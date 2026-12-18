"""Surprise v2 단계 0: 개발 D 와 선택용/점검용 분할, 미니 폐루프 개발 부분집합을 고정해 저장.

  python scripts/30_v2_split.py
"""
import _bootstrap  # noqa: F401

from pathlib import Path

from nursurp.utils.cfg import load_config, resolve
from nursurp.v2.split import dev_clips, miniloop_subset

CONFIG = "configs/surprise_v2.yaml"


def main():
    cfg = load_config(CONFIG)
    v = cfg["v2"]
    out = resolve(v["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    if (out / "dev_clips.csv").exists():
        print("이미 고정됨:", out / "dev_clips.csv"); return
    d = dev_clips(int(v["seed"]), float(v["select_frac"]))
    d.to_csv(out / "dev_clips.csv", index=False)
    m = miniloop_subset(d, int(v["miniloop_n"]), int(v["seed"]))
    m[["clip_token", "clip_dir", "city", "part"]].to_csv(out / "miniloop_clips.csv", index=False)
    print(f"개발 D {len(d)} 클립, 로그 {d.log_name.nunique()}개")
    print(d.groupby(["city", "part"]).size().unstack().to_string())
    print(f"미니 폐루프 부분집합 {len(m)}:", m.city.value_counts().to_dict())


if __name__ == "__main__":
    main()
