#!/usr/bin/env bash
# AlpaSim 폐루프 평가 가능성 점검 (1단계). 장면 몇 개로 네 가지를 확인한다.
#   ALPASIM_DIR=$HOME/alpasim OUT=$HOME/alpasim_checks bash alpasim/02_checks.sh [C1 C2 C3 C4]
# 인자가 없으면 네 점검을 모두 돈다. 각 점검은 독립적이라 하나가 실패해도 다음으로 간다.
#   C1 기준 실행: VaVAM 드라이버 + track_idm 교통, 장면 N개 (설치·렌더링·지표 확인)
#   C2 객체 정보 전달: C1 + send_vectorized_observation, 드라이버 로그에서 obstacles/lane_lines 수 확인
#   C3 카메라 없이: 렌더러 건너뛰기 (자체 플래너를 GPU 없이 돌릴 수 있는지)
#   C4 반응형 교통: catk 교통 모델 (가중치·GPU 필요)
set -uo pipefail
ALPASIM_DIR=${ALPASIM_DIR:-$HOME/alpasim}
OUT=${OUT:-$HOME/alpasim_checks}
N_SCENES=${N_SCENES:-3}
CHECKS=${*:-C1 C2 C3 C4}
mkdir -p "$OUT"
SUMMARY="$OUT/summary.txt"
: > "$SUMMARY"
cd "$ALPASIM_DIR" || { echo "ALPASIM_DIR 없음: $ALPASIM_DIR"; exit 1; }

COMMON=(deploy=local topology=1gpu driver=vavam
        "scenes.clip_ids=null" "scenes.suite_ids=[public_2601]" "scenes.limit_to_first_n=$N_SCENES")

note() { echo "$*" | tee -a "$SUMMARY"; }

run() {   # run <이름> <추가 인자...>
  local name=$1; shift
  local dir="$OUT/$name"
  rm -rf "$dir"
  echo "== $name: uv run alpasim_wizard ${COMMON[*]} $* wizard.log_dir=$dir"
  local t0=$SECONDS
  uv run alpasim_wizard "${COMMON[@]}" "$@" "wizard.log_dir=$dir" > "$OUT/$name.log" 2>&1
  local rc=$?
  local n_ok n_all
  n_ok=$(find "$dir/rollouts" -name _complete 2>/dev/null | wc -l | tr -d ' ')
  n_all=$(find "$dir/rollouts" -mindepth 2 -maxdepth 2 -type d 2>/dev/null | wc -l | tr -d ' ')
  note "$name: exit=$rc, 완료 롤아웃 $n_ok/$n_all, $((SECONDS - t0))초, 로그 $OUT/$name.log"
  [ -f "$dir/aggregate/metrics_results.txt" ] && sed 's/^/    /' "$dir/aggregate/metrics_results.txt" | head -20 | tee -a "$SUMMARY"
  return $rc
}

for c in $CHECKS; do
  case $c in
    C1)
      run C1_baseline trafficsim=track_idm
      ;;
    C2)
      run C2_vectorized trafficsim=track_idm \
        runtime.simulation_config.send_vectorized_observation=true wizard.log_level=DEBUG
      # 드라이버가 받은 객체·차로 수 (driver/main.py 의 DEBUG 로그)
      LINES=$(grep -rh "submit_vectorized_observation: timestamp_us" "$OUT/C2_vectorized" "$OUT/C2_vectorized.log" 2>/dev/null | head -2000)
      if [ -n "$LINES" ]; then
        note "C2: vectorized observation 수신 $(echo "$LINES" | wc -l | tr -d ' ')건, 예:"
        echo "$LINES" | sed -n '1p;$p' | sed 's/^/    /' | tee -a "$SUMMARY"
        OBS=$(echo "$LINES" | sed -n 's/.*obstacles=\([0-9]*\).*/\1/p' | sort -n | awk '{a[NR]=$1} END{if(NR) print "obstacles 최소/중앙/최대 =", a[1], a[int((NR+1)/2)], a[NR]}')
        note "    $OBS"
      else
        note "C2: 드라이버 로그에서 vectorized observation 을 찾지 못함 (로그 위치를 txt-logs 에서 직접 확인)"
      fi
      ;;
    C3)
      run C3_no_renderer trafficsim=track_idm runtime.endpoints.renderer.skip=true \
        || note "C3: 렌더러 없이 실행 실패. 기본 드라이버는 카메라가 필요하므로, 자체 플래너 플러그인(카메라 미사용)으로 다시 확인해야 함"
      ;;
    C4)
      if [ -f data/trafficsim-models/catk_v120/latest.ckpt ]; then
        run C4_catk trafficsim=catk
      else
        note "C4: catk 가중치 없음 (data/trafficsim-models/catk_v120/latest.ckpt), 건너뜀"
      fi
      ;;
    *) note "알 수 없는 점검: $c";;
  esac
done

{
  echo
  echo "== 환경 =="
  echo "AlpaSim $(git log -1 --format='%h %cd' --date=short)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} | tee -a "$SUMMARY"
echo "요약: $SUMMARY"
