#!/usr/bin/env bash
# AlpaSim 설치 (GPU 서버). 확인한 버전에 고정해서 받는다.
#   ALPASIM_DIR=$HOME/alpasim bash alpasim/01_setup.sh
# 필요: 00_preflight.sh 통과, HF_TOKEN 설정.
set -euo pipefail
ALPASIM_DIR=${ALPASIM_DIR:-$HOME/alpasim}
ALPASIM_COMMIT=${ALPASIM_COMMIT:-cce331e}      # reports/alpasim_feasibility.md 에서 확인한 버전
: "${HF_TOKEN:?HF_TOKEN 을 설정하세요}"

if [ ! -d "$ALPASIM_DIR/.git" ]; then
  git clone https://github.com/NVlabs/alpasim.git "$ALPASIM_DIR"
fi
cd "$ALPASIM_DIR"
git fetch --quiet origin
git checkout --quiet "$ALPASIM_COMMIT"
echo "AlpaSim: $(git log -1 --format='%h %cd' --date=short)"

# protos 컴파일, 예제 드라이버 모델, wizard 설치 (공식 절차)
# shellcheck disable=SC1091
source setup_local_env.sh

# 기본 드라이버(VaVAM) 자산: 점검 1~3 에 사용
bash data/download_vavam_assets.sh --model vavam-b

# catk 교통 모델 가중치 (git LFS, 점검 4 에 사용). 실패해도 설치는 계속한다.
if git lfs version >/dev/null 2>&1; then
  git lfs install --local >/dev/null
  git lfs pull --include "data/trafficsim-models/**" || echo "WARN: catk 가중치를 받지 못함 (점검 4 는 건너뜀)"
else
  echo "WARN: git lfs 없음, catk 가중치 생략"
fi
ls -la data/trafficsim-models 2>/dev/null || true

uv run alpasim_wizard --help >/dev/null && echo "설치 완료: $ALPASIM_DIR"
