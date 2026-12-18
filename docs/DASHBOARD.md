# 대시보드 화면 설명

연구 결과와 문서를 브라우저에서 보는 로컬 대시보드다. 서버 하나가 두 화면을 띄운다.

| 화면 | 주소 | 무엇을 보나 |
|---|---|---|
| **monitor** | http://127.0.0.1:8770/monitor | 연구 전체. 1부 요약부터 2부(기대 위반 축) 결과 · 계산 방법 · 설계 문서 · 검토 화면까지. **처음이면 여기서 시작** |
| **main** | http://127.0.0.1:8770/ | 1부(6일 실험) 운영 화면. Day 0~6 게이트, 실행(run)별 상세와 비교 |

대시보드는 파일을 **읽기만** 한다. 데이터를 바꾸거나 실험을 실행하지 않는다(검토 화면 서버 켜기 · 끄기만 예외). 15초마다 다시 읽는다.

---

## 1. 실행

```bash
make dashboard                       # = python scripts/dashboard.py → 브라우저가 열린다
python scripts/dashboard.py --no-browser --port 8770
```

서버 없이 파일 하나로 보기(공유용):

```bash
make dashboard-snapshot                                                   # main → monitoring/dashboard_snapshot.html
python scripts/dashboard.py --monitor-snapshot monitoring/monitor_snapshot.html   # monitor
```

스냅샷에는 로컬 경로와 실행 결과가 들어가므로 저장소에 올리지 않는다(`.gitignore` 에 있음).

---

## 2. 데이터가 없을 때 보이는 것

저장소를 새로 받은 직후에는 `data/` 가 비어 있다. 탭은 두 종류다.

| 종류 | 보이는 시점 | 해당 탭 |
|---|---|---|
| **문서 탭** | 바로 보인다 | 저장소의 `reports/*.md`, `configs/*.yaml`, `decisions.csv` 를 읽는 탭 (아래 표의 "원본"이 reports · configs인 탭) |
| **결과 탭** | 재현을 돌린 뒤 | `data/runs/`, `data/cache/` 결과 파일을 읽는 탭. 파일이 없으면 "… 없음"으로 비어 있다 |

결과 탭을 채우려면 [SETUP.md](SETUP.md) 5~6절대로 데이터를 받고 재현을 실행한다.

---

## 3. monitor 화면 (`/monitor`)

위쪽 탭 7개, "Surprise 개선"과 "Surprise 계산 방법" 안에 하위 탭이 있다. 주소 뒤 `#surprise` 처럼 탭 이름을 붙이면 바로 열린다.

### 3.1 위쪽 탭

| 탭 | 내용 | 원본 |
|---|---|---|
| 개요 | 1부 단계 진행, 핵심 지표, 효과 크기, 미니 폐루프 판정 | `data/runs/main/`, `data/cache/`, `data/runs/miniloop/` |
| 데이터·라벨 | 클립 · 샘플 수, 행동 라벨 분포, 스팟 체크 | `data/runs/main/` |
| 도시 전이 | LOCO 분해, 도시 간 맥락 · 단서 NLL 변화(H5) | `data/runs/main/loco_*.csv` 등 |
| 플래닝 | NPS · 플래너 비교, eval2 확인, 미니 폐루프 | `data/runs/main/nps_*.csv`, `data/runs/eval2/`, `data/runs/miniloop*/` |
| **Surprise 개선** | 연구의 중심. 하위 탭 두 줄(3.2) | 아래 표 |
| **Surprise 계산 방법** | v1과 최신 계산 방법(3.3) | `configs/surprise_method*.yaml` |
| 실행 로그 | 최근 로그, 오류, 1회 실행 잠금 파일 상태 | `data/runs/*.log`, `*/errors.jsonl`, 잠금 파일 |

### 3.2 Surprise 개선 — 하위 탭

**1행: 1부 · 롱테일 지도까지**

| 하위 탭 | 내용 | 원본 |
|---|---|---|
| 핵심 요약 | 연구 전체를 한 문서로 요약 | `reports/core_summary.md` |
| 핵심 용어 | 핵심 요약을 읽기 위한 용어 20개 + ML 기본 개념 | `reports/core_glossary.md` |
| 흐름 다이어그램 | 1부 · 2부 단계별 판정과 핵심 발견 | `configs/core_flow.yaml` |
| 진행 현황 | 개선 항목 상태(채택 · 기각 · 보류), 단계, 결정 기록 | `configs/surprise_v2_tracker.yaml`, `data/runs/surprise_v2/decisions.csv` |
| 항목별 설명 | 개선 항목마다 무엇 · 왜 · 결과 | `configs/surprise_v2_explain.yaml` |
| 롱테일 방법 비교 | 기준선 · 짝 비교 · 객체 AUC | `data/runs/surprise_v2/*.csv` |
| 두 축 (Surprise·위험도) | Surprise 축과 위험 축의 관계 | `data/runs/surprise_v2/surprise_risk/` |
| 롱테일 지도 | 세 축(맥락 · 단서 · 결합) 영역 · 점수 벡터 · 꼬리 의존 | `data/runs/surprise_v2/longtail/` |
| SRW 가중치 (정리) | Surprise 위험 가중 플래너 결과 | `data/runs/surprise_v2/srw/` |
| 영역 맵 | M1~M3 영역 맵 | `data/runs/surprise_v2/regionmap/` |
| 판단 관련성 | 판단 관련성 평가 | `data/runs/surprise_v2/decision_rel/` |

**2행: 2부 · 기대 위반 축과 후속**

| 하위 탭 | 내용 | 원본 |
|---|---|---|
| 기대 위반 · 결과 한눈에 | 가설별 판정과 핵심 수치 | `reports/ev_results_overview.md` |
| 기대 위반 · 최종 보고서 | 2부 최종 보고서 | `reports/expectation_violation_report.md` |
| 기대 위반 · eval3 | 사전 등록 확인 결과(+8.8%p 등) | `data/runs/eval3/`, `data/runs/expviol/` |
| 기대 위반 · ML 설명 | 정확도 · 혼동 행렬 · 보정 · 재현율 그래프 | `data/runs/expviol/metrics_cls.csv`, `confusion.csv`, `calib.csv` 등 |
| 기대 위반 · 코드 설명 | 코드 구조와 단계별 스크립트 | `reports/expectation_violation_code_guide.md` (= [ref/CODE_GUIDE.md](ref/CODE_GUIDE.md)) |
| 기대 위반 · 사람 검토 (참고) | 부분 판정 추세. **결론에 반영하지 않음** | `reports/expectation_violation_review_trend.md` |
| RefAV 외부 확인 (설계) | 다음 단계 1 설계 | `reports/refav_external_validation_plan.md` |
| 걸러낸 데이터 분석 (설계) | 걸러낸 데이터 분석 설계와 결과 | `reports/mined_data_analysis_plan.md` |
| 하류 효용 (설계) | 학습 기여 실험 설계 | `reports/downstream_utility_plan.md` |
| 용도 전환 (c안) | c1 스트레스 세트 · c2 감시기 | `reports/repurpose_plan.md` |
| 시뮬레이터 검증 (설계) | 시뮬레이터 검증 설계 | `reports/sim_validation_plan.md` |
| 카메라 파일럿 (설계) | 다음 단계 2 설계와 비용 | `reports/camera_pilot_plan.md` |
| 검토 화면 | 사람 검토 화면 7개 목록 · 진행률 · 서버 켜기/끄기 (3.4) | `scripts/*review*.py` |
| 용어 | 프로젝트 전체 용어 81개 | `reports/glossary.md` |

### 3.3 Surprise 계산 방법 — 하위 탭

| 하위 탭 | 내용 | 원본 |
|---|---|---|
| 코드 흐름 (5단계) | 1부(v1) 계산: 샘플 → P_prior · P_cue → Surprise · 사분면 | `configs/surprise_method.yaml` |
| 머신러닝 관점 | 1부(v1)를 ML 관점으로 | `configs/surprise_method.yaml` |
| 코드 흐름 (최신: 롱테일 지도 + 기대 위반 · 시간 축) | 최신 계산 8단계와 코드 위치 | `configs/surprise_method_latest.yaml` (= [ref/METHOD_CODE_FLOW.md](ref/METHOD_CODE_FLOW.md)) |
| 머신러닝 관점 (최신) | 최신 계산을 ML 관점으로 | `configs/surprise_method_latest.yaml` (= [ref/METHOD_ML.md](ref/METHOD_ML.md)) |

### 3.4 검토 화면 탭

사람이 장면을 보고 판정하는 화면 7개를 모아 보여 준다. 각 줄의 버튼으로 해당 검토 서버를 켜고 끈다.

| 검토 화면 | 스크립트 | 포트 |
|---|---|---|
| 라벨 스팟 체크 | `scripts/03b_review_spotcheck.py` | 8765 |
| Day 4 상위 BEV 판정 | `scripts/06c_review_top.py` | 8766 |
| v1 블라인드 검토 | `scripts/07b_review_ui.py` | 8767 |
| 판단 관련성 매칭 검토 | `scripts/54_dr_review.py` | 8771 |
| 기대 위반 검토 (P5·P6) | `scripts/63_ev_review.py` | 8772 |
| 최종 모델 블라인드 검토 | `scripts/73_final_review.py` | 8773 |
| 벡터맵 · 기대 위반 · 시간 축 검토 | `scripts/74_vector_review.py` | 8774 |

- 판정 결과(`data/runs/**/review*.csv`)와 출처 키는 저장소에 없다. 새로 검토하려면 해당 스크립트의 `--build` 로 그림부터 만든다.
- 사람 검토는 이번 연구 결론에 반영하지 않았다.

---

## 4. main 화면 (`/`)

1부를 Day 단위로 운영할 때 쓴 화면이다. 왼쪽 위에서 실행(run, `data/runs/<이름>/`)을 고른다. 실행 결과가 없으면 "실행 결과가 없습니다"가 뜬다(`make demo` 로 합성 결과를 만들 수 있다).

| 탭 | 내용 | 주요 원본 (`data/runs/<run>/`) |
|---|---|---|
| 개요 | Day 0~6 게이트 통과 여부 | 아래 파일 전체 |
| 데이터 · Day 0–1 | 샘플 수 · 트랙 연속률 · 라벨 분포 · 스팟 체크 | `sample_stats.csv`, `label_dist.csv`, `spotcheck.csv` |
| 모델 · Day 2–3 | 맥락 항 ablation, 단서 모델 NLL · ECE · 보정 그림 | `prior_ablation.csv`, `*.png` |
| 점수 · Day 4 | 클립 점수 분포, 사분면, 상위 클립 | `data/cache/score/<키>/clip_scores*.parquet`, `quadrants.csv` |
| 검토·평가 · Day 5 | 블라인드 검토 precision@50, 중간 집계 | `review.csv`, `interim/` |
| ODD · Day 6 | 도시 · 시간대별 분석 | `odd.csv` |
| LOCO · H5 | 도시 제외 교차 검증, 맥락 · 단서 분해 | `loco_*.csv`, `context_shift.csv`, `cue_vs_prior_seeds.csv` |
| 플래너 · NPS | NPS 요약 · 짝 비교 · 민감도 | `nps_*.csv`, `keyframe_summary.csv`, `interaction_*.csv` |
| eval2 확인 | eval2 사전 등록 확인 | `data/runs/eval2/` |
| 실행 비교 | 여러 run의 지표 비교 | 각 run의 `meta.json` · 요약 csv |
| 보고서 | `reports/*.md` 목록과 본문 | `reports/` |

---

## 5. 코드 구조 (화면을 고칠 때)

| 파일 | 역할 |
|---|---|
| `scripts/dashboard.py` | HTTP 서버 · API(`/api/monitor`, `/api/runs`, `/api/run/<이름>`, `/api/reports`, 검토 서버 켜기 · 끄기) · 스냅샷 |
| `src/nursurp/monitor/collect.py` | main 화면 데이터 수집(run별 파일 읽기, Day 게이트 판정) |
| `src/nursurp/monitor/overview.py` | monitor 화면의 위쪽 탭 데이터 수집 |
| `src/nursurp/monitor/surprise_v2.py` | Surprise 개선 · 계산 방법 탭 데이터 수집, 검토 화면 목록(`REVIEW_SCREENS`) |
| `monitoring/monitor.html` · `monitor.js` | monitor 화면 |
| `monitoring/dashboard.html` · `app.js` | main 화면 |

- 새 문서 탭 추가: `surprise_v2.py` 에서 md를 읽어 `out` 에 넣고, `monitor.js` 의 하위 탭 목록과 렌더 함수에 추가한다.
- 테스트: `tests/test_monitor.py`.
