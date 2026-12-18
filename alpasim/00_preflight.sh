#!/usr/bin/env bash
# AlpaSim 사전 점검 (GPU 서버에서 실행). 아무것도 설치하거나 바꾸지 않는다.
#   bash alpasim/00_preflight.sh
# 결과: 항목마다 PASS / FAIL / WARN. FAIL 이 하나라도 있으면 종료 코드 1.
set -u
FAIL=0
pass() { printf "PASS  %s\n" "$*"; }
fail() { printf "FAIL  %s\n" "$*"; FAIL=1; }
warn() { printf "WARN  %s\n" "$*"; }
ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }   # $1 >= $2

echo "== OS =="
uname -srm
[ "$(uname -s)" = "Linux" ] && pass "Linux" || fail "Linux 가 아님 ($(uname -s)). 문서의 설치 예시는 Ubuntu 기준"

echo "== NVIDIA GPU / 드라이버 =="
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
  ver_ge "$DRV" "580" && pass "드라이버 $DRV (R580 이상, NuRec 26.10 렌더러 요구)" || fail "드라이버 $DRV < R580"
  VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | sort -n | tail -1)
  if [ "$VRAM" -ge 40000 ]; then pass "최대 VRAM ${VRAM} MiB"; else warn "최대 VRAM ${VRAM} MiB (40 GB 미만: Alpamayo 드라이버는 불가, VaVAM·자체 플래너는 확인 필요)"; fi
  CUDA=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)
  ver_ge "$CUDA" "12.8" && pass "CUDA $CUDA (12.8 이상)" || fail "CUDA $CUDA < 12.8"
else
  fail "nvidia-smi 없음"
fi

echo "== Docker =="
if command -v docker >/dev/null; then
  docker info >/dev/null 2>&1 && pass "docker 를 sudo 없이 실행 가능" || fail "docker 를 sudo 없이 실행할 수 없음 (sudo usermod -aG docker \$USER 후 재로그인)"
  docker compose version >/dev/null 2>&1 && pass "docker compose: $(docker compose version --short 2>/dev/null)" || fail "docker compose 플러그인 없음"
  docker buildx version >/dev/null 2>&1 && pass "docker buildx 있음" || fail "docker buildx 플러그인 없음"
  if docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi -L >/dev/null 2>&1; then
    pass "NVIDIA Container Toolkit (컨테이너에서 GPU 보임)"
  else
    fail "컨테이너에서 GPU 를 못 봄 (NVIDIA Container Toolkit 설치·설정 필요)"
  fi
else
  fail "docker 없음"
fi

echo "== 도구 =="
if command -v uv >/dev/null; then
  UV=$(uv --version | awk '{print $2}')
  ver_ge "$UV" "0.9.17" && pass "uv $UV" || fail "uv $UV < 0.9.17 (uv self update)"
else fail "uv 없음 (curl -LsSf https://astral.sh/uv/install.sh | sh)"; fi
command -v cargo >/dev/null && pass "cargo $(cargo --version | awk '{print $2}')" || fail "cargo 없음 (rustup 으로 설치)"
command -v git >/dev/null && pass "git" || fail "git 없음"
git lfs version >/dev/null 2>&1 && pass "git lfs (catk 가중치용)" || warn "git lfs 없음 (catk 교통 모델 가중치를 받으려면 필요)"

echo "== Hugging Face =="
if [ -n "${HF_TOKEN:-}" ]; then
  pass "HF_TOKEN 설정됨"
  CODE=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" \
    "https://huggingface.co/api/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec/tree/26.01")
  case "$CODE" in
    200) pass "NuRec 데이터셋 접근 가능 (gated 승인됨)";;
    401|403) fail "NuRec 데이터셋 접근 거부 ($CODE): 데이터셋 페이지에서 access 요청 필요";;
    *) warn "NuRec 데이터셋 확인 응답 $CODE";;
  esac
else
  fail "HF_TOKEN 미설정 (export HF_TOKEN=...)"
fi

echo "== 디스크 =="
df -h . | tail -1
AVAIL=$(df -Pk . | tail -1 | awk '{print int($4/1024/1024)}')
[ "$AVAIL" -ge 200 ] && pass "여유 ${AVAIL} GB" || warn "여유 ${AVAIL} GB (이미지·장면 캐시에 수백 GB 권장, 장면 전체 크기는 문서에 없음)"

echo
[ $FAIL -eq 0 ] && echo "사전 점검 통과" || echo "FAIL 항목을 해결한 뒤 다시 실행"
exit $FAIL
