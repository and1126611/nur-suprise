#!/usr/bin/env bash
# nuReasoning devkit 을 연구에 쓴 커밋으로 받아 현재 Python 환경에 설치한다.
#   bash scripts/setup_devkit.sh            # 기본 위치: ../nureasoning-devkit
#   NUREASONING_DEVKIT=~/src/devkit bash scripts/setup_devkit.sh
#
# --no-deps 로 설치한다: devkit 의 requirements 는 학습용(transformers · CUDA torch 등)까지 포함하지만
# 이 연구는 nureasoning.common · nureasoning.planning 만 쓰고, 필요한 패키지는 requirements.txt 에 있다.
set -euo pipefail

DEVKIT_REPO="https://github.com/nureasoning/nureasoning-devkit.git"
DEVKIT_COMMIT="890dac2575bbfed624cef9e09280b8bdf1488e5a"   # 2026-11-03, 연구에 쓴 커밋
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${NUREASONING_DEVKIT:-$ROOT/../nureasoning-devkit}"

if [ ! -d "$DEST/.git" ]; then
  echo "[devkit] clone → $DEST"
  git clone "$DEVKIT_REPO" "$DEST"
fi
echo "[devkit] checkout $DEVKIT_COMMIT"
git -C "$DEST" fetch --quiet origin || true
git -C "$DEST" checkout --quiet "$DEVKIT_COMMIT"

echo "[devkit] pip install -e (no deps)"
python -m pip install -e "$DEST" --no-deps

python - <<'PY'
import nureasoning, nureasoning.planning.benchmark, nureasoning.common.pickle_io  # noqa: F401
print("[devkit] import OK:", nureasoning.__file__)
PY
