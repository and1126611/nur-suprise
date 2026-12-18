# nur-suprise — 자율주행 엣지 케이스를 위한 인간 맥락 이해 다층 맵

스포츠(테니스) 선수의 행동 예측 로직을 빌려, nuReasoning 주행 데이터에서 **상황 맥락 × 움직임 단서 × 기대 위반 × 시간**
다층 맵을 만들고, 같은 검토 예산에서 학습 가치가 큰 엣지 케이스를 더 찾는지 검증한 연구 코드다.

- **1부 · Surprise:** 맥락만 본 예측(P_prior)과 움직임만 본 예측(P_cue)의 차이로 위험을 맞히려 했으나, 위험 위에 더하는 몫이 없었다.
- **2부 · 기대 위반 축:** 질문을 "무엇이 예상을 어겼나"로 바꿨다. 기대 위반 점수(V_L1 초과)와 물리 잔차를 결합하면
  숨긴 범주 사건 재현율@5%가 CTRV 대비 **+8.8%p [+5.1, +13.7]** (eval3 사전 등록 확인). 학습 기여는 확인되지 않았다.

| 문서 | 내용 |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | **처음 받은 사람용 설치 · 데이터 · 재현 가이드** |
| [docs/DASHBOARD.md](docs/DASHBOARD.md) | 대시보드 두 화면(monitor · main)과 탭별 설명 |
| [docs/ref/CODE_GUIDE.md](docs/ref/CODE_GUIDE.md) | 2부(기대 위반 축) 코드 설명: 모듈 · 단계별 스크립트 · 안전장치 · 학습 설정 |
| [docs/ref/METHOD_CODE_FLOW.md](docs/ref/METHOD_CODE_FLOW.md) | 계산 방법(최신) 코드 흐름 8단계: 롱테일 지도 + 기대 위반 · 시간 축 |
| [docs/ref/METHOD_ML.md](docs/ref/METHOD_ML.md) | 계산 방법(최신) 머신러닝 관점: 문제 설정 · 모델 · 손실 분해 · 평가 |
| [docs/ref/PART1_NOTES.md](docs/ref/PART1_NOTES.md) | 1부 운영 메모: Day 0~6 실행 순서 · schema 필드 매핑 · 캐시 규칙 · 설계서와의 차이 |
| [reports/SUMMARY.md](reports/SUMMARY.md) | 연구 전체 현황 |
| [reports/expectation_violation_report.md](reports/expectation_violation_report.md) | 최종 결과 |
| [reports/core_summary.md](reports/core_summary.md) | 핵심 요약 |

## 빠른 시작

```bash
# 0) Hugging Face 계정 → nuReasoning 접근 승인 → hf auth login   (docs/SETUP.md 1절)
conda env create -f environment.yml && conda activate nur-surprise
make setup            # 패키지 · 이 저장소 · nuReasoning devkit(고정 커밋) 설치
make check            # 환경 · HF 접근 · 데이터 점검
make test             # 단위 테스트 (데이터 불필요)
make data-main        # 개발 세트 3,000 클립, 비센서만 (약 37 GB)
make reproduce-dev    # 1부 → 2부 개발 세트 재실행
```

데이터 원본(`data/`)은 라이선스상 저장소에 없다. 연구에 쓴 클립 목록은 `manifests/` 에 고정돼 있다.

## 검증 대시보드

`make dashboard` → http://127.0.0.1:8770/monitor (연구 전체) · http://127.0.0.1:8770/ (1부 운영 화면).
화면과 탭별 설명, 데이터 없이 보이는 탭은 [docs/DASHBOARD.md](docs/DASHBOARD.md).

## 구조

1부 시작 때의 운영 메모(Day 0~6 실행 순서, schema 필드 매핑, 캐시 규칙, 설계서와의 차이)는 [docs/ref/PART1_NOTES.md](docs/ref/PART1_NOTES.md)로 옮겼다.

```text
configs/   default.yaml(실험) schema.yaml(필드 매핑) keywords.yaml(reasoning) demo.yaml(합성 리허설)
src/nursurp/
  io/        fields(경로 접근) loader(Clip) tracking fetch(A/B1/B2) clip_index probe synth
  labels/    classes(VEH 5, PED 4) labeler(규칙·모호 플래그)
  context/   map_query(차선·주행가능영역 래스터) features(이산 맥락, 백오프 계층)
  prior/     table(계층 Dirichlet 축소 + 하드 백오프, β·n_min 탐색)
  cue/       physics(CTRA) features(과거 2초) model(LR + 온도) calibrate(NLL·ECE·신뢰도 그림)
  score/     divergence(JS) quadrant compute(점수 표) aggregate(클립 집계·랭킹)
  eval/      metrics review(블라인드) render_bev keywords odd baselines
  samples.py(클립 → 샘플 행)  folds.py(로그 단위)  crossfit.py(out-of-fold)
  utils/     geometry(numpy 전용) cache(parquet) parallel(spawn) cfg cli
scripts/   00_probe_repo 00b_inspect_clip 00c_make_synth 01_fetch_subset 02_build_samples
           03_spotcheck_labels 04_prior 05_cue 06_score 07_render_review 08_eval 09_odd
  v2/        longtail(결합 모델·롱테일 지도) expviol(기대 위반·Shapley·시간 축) queries(숨긴 범주 쿼리) …
  planning/ sim/  devkit NPS 채점 · 규칙 플래너 · 미니 폐루프
scripts/   10~55: 1부 후속(LOCO·NPS·eval2·영역 맵)  56~66: 2부 기대 위반 축  67~74: 후속 탐색·검토 화면
           dashboard.py  check_env.py  setup_devkit.sh
docs/      SETUP.md(설치·데이터·재현)  DASHBOARD.md(대시보드 화면 설명)
  ref/     CODE_GUIDE.md(2부 코드 설명)  METHOD_CODE_FLOW.md · METHOD_ML.md(계산 방법 최신판)  PART1_NOTES.md(1부 운영 메모)
manifests/ main.txt eval2.txt eval3.txt (연구에 쓴 클립 목록)
monitoring/ 대시보드 화면(html·js)
reports/   연구 문서(md) · 사전 등록(prereg_*)
tests/     test_io test_labels test_context_prior test_cue test_score test_eval test_slow_cache(-m slow)
data/      raw/(읽기 전용, 외장 SSD 심볼릭 링크 가능) cache/<stage>/<key>/ runs/<run>/
```
