"""연구를 이어 가기 위한 환경 점검. 항목마다 OK / 경고 / 실패를 출력한다.

  python scripts/check_env.py            # 패키지 · devkit · HF 로그인 · 데이터셋 접근 · 로컬 데이터
  python scripts/check_env.py --offline  # 네트워크 점검(HF) 생략

실패가 있으면 종료 코드 1. 해결 방법은 docs/SETUP.md 의 해당 단계를 본다.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "nureasoning/nuReasoning"
PKGS = ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "shapely", "matplotlib", "yaml", "tqdm",
        "psutil", "PIL", "huggingface_hub"]
OPTIONAL = {"torch": "NPS 채점(devkit planning.benchmark)", "pytest": "테스트"}
SUBSETS = {"main": "data/raw/nureasoning", "eval2": "data/raw/eval2", "eval3": "data/raw/eval3"}

fails = 0


def say(ok, msg, hint=""):
    global fails
    tag = {True: "OK  ", False: "실패", None: "경고"}[ok]
    if ok is False:
        fails += 1
    print(f"[{tag}] {msg}" + (f"\n        → {hint}" if hint else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()

    v = sys.version_info
    say(v >= (3, 11), f"Python {v.major}.{v.minor}.{v.micro}", "" if v >= (3, 11) else "Python 3.11 이상 (권장 3.14, environment.yml)")

    for m in PKGS:
        try:
            mod = importlib.import_module(m)
            say(True, f"{m} {getattr(mod, '__version__', '')}")
        except ImportError:
            say(False, f"{m} 없음", "pip install -r requirements.txt")
    for m, why in OPTIONAL.items():
        try:
            mod = importlib.import_module(m)
            say(True, f"{m} {getattr(mod, '__version__', '')}")
        except ImportError:
            say(None, f"{m} 없음 — {why}에 필요", "pip install -r requirements.txt")

    try:
        import nursurp  # noqa: F401
        say(True, "nursurp 패키지 (pip install -e .)")
    except ImportError:
        sys.path.insert(0, str(ROOT / "src"))   # scripts/_bootstrap.py 와 같은 방식
        try:
            import nursurp  # noqa: F401
            say(None, "nursurp: 설치 안 됨, scripts/ 는 src 경로로 실행 가능",
                "노트북·다른 위치에서 쓰려면 pip install -e . --no-deps")
        except ImportError:
            say(False, "nursurp 패키지를 찾을 수 없음", "저장소 루트에서 pip install -e . --no-deps")

    try:
        import nureasoning
        import nureasoning.common.pickle_io  # noqa: F401  annotation pkl 이 devkit 클래스를 참조
        say(True, f"nuReasoning devkit: {Path(nureasoning.__file__).parent}")
        try:
            import nureasoning.planning.benchmark  # noqa: F401
            say(True, "devkit planning.benchmark (NPS)")
        except ImportError as e:
            say(None, f"devkit planning.benchmark import 실패: {e}", "pip install torch (CPU 판으로 충분)")
    except ImportError:
        say(False, "nuReasoning devkit 없음", "bash scripts/setup_devkit.sh")

    if not a.offline:
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            who = api.whoami()
            say(True, f"Hugging Face 로그인: {who.get('name', '?')}")
            try:
                info = api.dataset_info(REPO_ID)
                say(True, f"데이터셋 접근 가능: {REPO_ID} (revision {info.sha[:10]})")
            except Exception as e:  # noqa: BLE001
                say(False, f"데이터셋 접근 불가: {type(e).__name__}",
                    f"https://huggingface.co/datasets/{REPO_ID} 에서 접근 요청 → 승인 후 다시 실행")
        except Exception as e:  # noqa: BLE001
            say(False, f"Hugging Face 로그인 안 됨: {type(e).__name__}", "hf auth login (또는 HF_TOKEN 환경 변수)")

    for name, rel in SUBSETS.items():
        man = ROOT / "manifests" / f"{name}.txt"
        want = len(man.read_text().split()) if man.exists() else 0
        have = sum(1 for _ in (ROOT / rel / "data").glob("*/*/*/**/metadata.json")) if (ROOT / rel / "data").exists() else 0
        ok = True if want and have >= want else None
        say(ok, f"데이터 {name}: {have}/{want} 클립 ({rel})", "" if ok else f"make data-{name}")

    print("\n점검 결과:", "모두 통과" if fails == 0 else f"실패 {fails}개 — docs/SETUP.md 참고")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
