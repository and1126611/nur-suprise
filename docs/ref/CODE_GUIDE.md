# 코드 가이드 — 기대 위반 축 실험

연구 2부(기대 위반 축 실험: P0~P4c, eval3 확인, 기술 지표)가 코드에서 어떻게 구현됐는지 데이터가 흐르는 순서대로 정리한다.

- 내용은 대시보드 "Surprise 개선 → 기대 위반 · 코드 설명" 탭과 같다(원본 [reports/expectation_violation_code_guide.md](../../reports/expectation_violation_code_guide.md), 2026-12-17).
- 계산 방법 자체는 [METHOD_CODE_FLOW.md](METHOD_CODE_FLOW.md)(코드 흐름)와 [METHOD_ML.md](METHOD_ML.md)(머신러닝 관점)에 있다.
- 설치와 데이터 준비는 [SETUP.md](../SETUP.md), 결과 수치는 [최종 보고서](../../reports/expectation_violation_report.md)와 [계획서](../../reports/expectation_violation_plan.md) 11~19절을 본다.

## 앞 단계: 2부가 읽는 입력

2부 스크립트(56~66)는 1부와 롱테일 지도 단계가 만든 파일을 읽는다. 처음 받은 저장소라면 [SETUP.md 6.2절](../SETUP.md#62-개발-세트-1부surprise--2부기대-위반-축)의 1~5단계를 먼저 실행한다(`make reproduce-dev` 는 1~10단계를 한 번에 실행).

| 입력 | 만드는 단계 | 쓰는 곳 |
|---|---|---|
| `data/cache/samples/4b6d07f307/` (샘플 · 단서 특징 · 클립 목록) | `02_build_samples.py` | 56 · 64 |
| `data/cache/prior/8ab09afbe7/prior_probs.parquet` (P_prior, 교차 적합) | `04_prior.py` | 56 |
| `data/cache/cue/49464a1d72/cue_probs.parquet` (P_cue, 교차 적합) | `05_cue.py` | 56 |
| `data/runs/surprise_v2/dev_clips.csv` (선택용 · 점검용 분할) | `30_v2_split.py` | 57 · 58 |
| `data/runs/surprise_v2/longtail/samples.parquet` (결합 모델 · 롱테일 지도) | `38`~`40` | 56 · 57 · 58 · 64 |
| `data/runs/surprise_v2/risk/risk_feats.parquet` (간격 · TTC 위험 특징) | `41_risk_feats.py` | 61 · 64 |

캐시 키(`4b6d07f307` 등)는 `configs/default.yaml` 의 해시라, 이 설정을 바꾸지 않으면 연구 때와 같은 키가 만들어진다.

## 전체 구조

공통 모듈 2개와 단계별 스크립트 10개로 되어 있다. 정의와 통과 기준은 설정 파일에서 읽는다.

```
configs/expviol.yaml            ← P0: 정의·통과 기준 사전 고정 (코드는 여기서 값을 읽음)
src/nursurp/v2/expviol.py       ← 공통 수학: 결합 모델, Shapley, KL, 시간 축 우도, Cramér's V
src/nursurp/v2/queries.py       ← 채점표: 트랙 쿼리 12종
scripts/56 → 57 → 58 → 59 → 60 → 61 → 62 → (63 검토 UI) → 64 eval3 → 66 지표
산출물: data/runs/expviol/*.parquet|csv, data/runs/eval3/*
```

## 1. 공통 모듈: src/nursurp/v2/expviol.py

| 함수 | 하는 일 |
|---|---|
| [joint_proba](../../src/nursurp/v2/expviol.py#L62) | 결합 모델 P_joint 학습과 예측. ① 단서 특징을 윈저화(1~99%)와 표준화([_prep](../../src/nursurp/v2/expviol.py#L44)) ② 단서 로지스틱 회귀로 P_cue — **학습 부분 안에서 3-fold OOF**로 만들어 결합 모델이 과적합된 단서 확률을 보지 않게 함 ③ 입력 = [log P_prior, log P_cue, 둘의 외적 16개] → 로지스틱 회귀 |
| [nll](../../src/nursurp/v2/expviol.py#L83) · [kl](../../src/nursurp/v2/expviol.py#L87) | 샘플별 −log P(y)와 KL(P‖Q). 위반 점수 L0, L1, D가 모두 이 두 함수에서 나옴 |
| [subsets](../../src/nursurp/v2/expviol.py#L23) · [shapley](../../src/nursurp/v2/expviol.py#L27) | 단서 그룹 5개의 부분집합 32개와 정확한 Shapley 값. 가중치 \|S\|!(n−\|S\|−1)!/n! 을 곱해 s(S∪g) − s(S)를 더함 |
| [fit_motion](../../src/nursurp/v2/expviol.py#L100) | 시간 축 모델. 행동 클래스마다 0.5초 이동량(전방·횡)의 평균 = 선형식 [1, v, a, ω, vω], 분산 = c₀ + c₁·v (속도에 비례하는 이분산) |
| [surprise_t](../../src/nursurp/v2/expviol.py#L120) · [entropy_t](../../src/nursurp/v2/expviol.py#L136) | 순간 놀람 = −log Σ_k P_joint(k)·N(Δx; μ_k, σ²_k). 혼합 엔트로피 Ĥ_t를 빼서 초과 놀람을 만듦 |
| [abruptness](../../src/nursurp/v2/expviol.py#L131) | 갑작스러움 A = max(s⁺) / Σ s⁺ |
| [cramers_v](../../src/nursurp/v2/expviol.py#L144) | H1 직교성 지표 |

## 2. 채점표: src/nursurp/v2/queries.py

- [kin](../../src/nursurp/v2/queries.py#L38): 궤적에서 속도, 가속도, 종·횡 속도를 계산한다. 진행 방향은 ±5프레임 순변위로 구하고, 이동 속도가 기준(차량 1.0, 보행자 0.5 m/s) 이상일 때만 정의한다. 정지한 객체의 위치 흔들림이 유턴이나 방향 반전으로 잡히던 문제를 이렇게 고쳤다.
- [vehicle_onsets](../../src/nursurp/v2/queries.py#L65): 차량 쿼리 8종의 시작 프레임. 예: 급정지 = 가속도 ≤ −3 m/s²가 5프레임 이상 지속되고 직전 속도 ≥ 3 m/s / 후진 = 종방향 속도 ≤ −0.5 m/s가 10프레임 이상 / 끼어들기 = 자차 앞 30 m 안에서 2초 전 횡거리 > 2 m였다가 지금 < 1 m
- [pedestrian_onsets](../../src/nursurp/v2/queries.py#L111): 보행자 쿼리 4종(출발, 달리기, 방향 반전, 자차 경로 진입)
- [window_hits](../../src/nursurp/v2/queries.py#L132): 시작 프레임이 (t0, t0+3초] 안에 있으면 그 샘플의 사건으로 센다.

## 3. 단계별 스크립트

| 단계 | 스크립트 | 핵심 처리 | 산출물 |
|---|---|---|---|
| **P1** | [56_ev_bk.py](../../scripts/56_ev_bk.py) | [load](../../scripts/56_ev_bk.py#L28): 기존 사전확률(교차 적합)과 단서 특징을 합침. [task](../../scripts/56_ev_bk.py#L46): (유형 × fold × 부분집합) = 2 × 5 × 32 = **320개 재학습**을 병렬로 실행, 각 작업이 점검 fold의 샘플별 NLL 반환. [main](../../scripts/56_ev_bk.py#L58): V_L0 = 빈 집합 NLL, V_L1 = 전체 집합 NLL, D = kl(P_전체, P_빈집합), B_k = shapley(...), V_L1 초과 = V_L1 − 선택 부분 클래스 평균 | `bk.parquet`, `h0.csv` |
| 쿼리 | [57_ev_queries.py](../../scripts/57_ev_queries.py) | 클립마다 궤적을 읽어 쿼리 12종의 시작 프레임을 구하고 샘플에 붙임. 빈도 규칙(점검 부분 사건 ≥ 30건 중 가장 드문 4개)으로 숨길 범주 선정 | `queries.parquet`, `hidden.csv` |
| **P2** | [58_ev_temporal.py](../../scripts/58_ev_temporal.py) | 샘플 하나를 0.5초 구간 5개로 나누고, 선택 부분으로 `fit_motion` 적합 → `surprise_t − entropy_t` → s⁺(선택 부분 중앙값 초과분), A, τ(95분위를 처음 넘은 시점부터 박스 TTC < 3초가 될 때까지) | `segments.parquet`, `temporal.parquet` |
| **P3** | [59_ev_h1h3.py](../../scripts/59_ev_h1h3.py) | H1: V_L1 3단계(<80 / 80~95 / ≥95분위) × 구역·도시·시간대·위험 영역의 Cramér's V. H3: 상호작용 없는 모델, 그래디언트 부스팅, 도시별 학습으로 점수를 다시 계산해 Kendall τ | `h1.csv`, `h3.csv` |
| **P4** | [60_ev_expA.py](../../scripts/60_ev_expA.py) | 방법별 점수를 유형 안 백분위 순위로 바꾸고, 상위 5% 안에 사건의 샘플이 하나라도 있으면 "찾음"(사건 단위). 로그 부트스트랩 200회 | `expA_recall.csv`, `expA_primary.csv` |
| **P4b** | [61_ev_early_D.py](../../scripts/61_ev_early_D.py) | 로지스틱 사다리 M0 물리(간격·TTC·접근) → M1 +단서 H → M2 +맥락 엔트로피 → M3 +D. 선택 부분 음성의 95분위를 임계값으로 해서 FPR 5%에서 재현율 | `early_D.csv` |
| **P4c** | [62_ev_perception.py](../../scripts/62_ev_perception.py) | 위치·방향에 잡음을 넣고 프레임 5%를 빼서 단서를 다시 계산(K_on) → 같은 결합 모델로 점수 → 원래 점수(K_off)와 비교 | `perception.parquet` |
| 검토 | [63_ev_review.py](../../scripts/63_ev_review.py) | 블라인드 검토 화면(포트 8772). 출처 키는 `_key.csv`에 분리. **결론에 반영하지 않았고, 판정 데이터는 저장소에 없다** | `review/` |
| **eval3** | [64_ev_eval3.py](../../scripts/64_ev_eval3.py) | [frozen_models](../../scripts/64_ev_eval3.py#L116): 개발 세트로만 모든 모델 적합. [score_samples](../../scripts/64_ev_eval3.py#L134): eval3에 적용. [recall_at](../../scripts/64_ev_eval3.py#L160): 사건 단위 재현율. max-rank = max(V_L1 초과 순위, 잔차 순위). `eval3.done`이 있으면 다시 실행되지 않음(1회 잠금) | `eval3_verdict.json`, `eval3_results.csv` |
| 지표 | [66_ev_metrics.py](../../scripts/66_ev_metrics.py) | [cls_metrics](../../scripts/66_ev_metrics.py#L27): 정확도, 균형 정확도, macro-F1, NLL, ECE, 혼동 행렬, 보정 구간, 탐지 혼동 행렬 | `metrics_cls.csv` 등 |

## 4. 코드에 넣은 안전장치

- **누수 방지 1:** 모든 점수는 교차 적합으로 계산한다(56의 `model_fold != fold`로 학습). 단서 확률도 학습 부분 안에서 다시 3-fold로 만든다(`joint_proba`).
- **누수 방지 2:** 선택 부분과 점검 부분은 로그 단위로 나눈다. 클래스 평균, 임계값, 운동 모델처럼 기준이 되는 값은 선택 부분으로만 정한다.
- **사전 고정:** 정의와 통과 수치는 `configs/expviol.yaml`에서 읽는다. 바뀐 내용은 결과를 보기 전에 `data/runs/surprise_v2/decisions.csv`에 기록했다.
- **1회 실행:** 64는 `eval3.done` 잠금 파일을 확인한다. 실행 전 21개 파일의 SHA256을 `reports/prereg_eval3/SHA256SUMS`와 비교했다.
- **병렬 처리:** BLAS 스레드를 1로 고정하고(`OMP_NUM_THREADS=1` 등) 작업자 10~11개를 쓴다. 그렇지 않으면 스레드 경쟁으로 6배 이상 느려졌다.
- **테스트:** `tests/test_expviol.py`, `tests/test_queries.py`. Shapley 합이 전체 효과와 같은지, 단서를 섞으면 기여가 0이 되는지, 정지 흔들림이 유턴으로 잡히지 않는지 등. `make test` 로 전체 168개 실행(데이터 불필요).

## 5. 다시 실행하는 법

```
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/56_ev_bk.py --workers 11        # P1 B_k · 관문 1 (약 1분)
python scripts/57_ev_queries.py --workers 10   # 쿼리 12종 · 숨긴 범주
python scripts/58_ev_temporal.py --workers 10  # P2 시간 축
python scripts/59_ev_h1h3.py --workers 10      # P3 H1 · H3
python scripts/60_ev_expA.py                   # P4 실험 A
python scripts/61_ev_early_D.py                # P4b 조기 경보
python scripts/62_ev_perception.py             # P4c 인지 탓 분해
python scripts/66_ev_metrics.py                # 기술 지표 (정확도 · 혼동 행렬)
```

- 앞 단계 입력이 있어야 한다(위 "앞 단계" 표).
- eval3 확인(64)은 eval3 데이터와 샘플 캐시가 필요하다. 실행 명령과 1회 잠금(`data/runs/eval3/eval3.done`)은 [SETUP.md 6.3절](../SETUP.md#63-eval3-확인-사전-등록-1회-실행)을 본다.
- 작업자 수는 CPU 코어 수에 맞춘다(연구는 10~11개).

## 6. 학습 설정 (epochs · batch_size 대신)

이 실험에는 epochs나 batch_size가 없다. 신경망을 미니배치로 학습한 모델이 없고, 모두 전체 데이터를 한 번에 쓰는 볼록 최적화·부스팅·닫힌 해이기 때문이다.

| 모델 | 구현 | 학습 방식 | 설정 |
|---|---|---|---|
| 사전확률 P_prior | 맥락 칸별 빈도 + 계층 축소 | 반복 학습 없이 빈도를 셈 | 축소 강도 β 후보 1 ~ 10,000 중 교차 검증으로 선택 |
| 단서 모델 P_cue | scikit-learn `LogisticRegression` (lbfgs) | **전체 데이터를 한 번에** 넣는 볼록 최적화(full-batch), 수렴할 때까지 반복 | `max_iter=2000`, 규제 C 후보 {0.01, 0.1, 1, 10} 중 선택, 윈저화 1~99% (`configs/default.yaml` `cue:`) |
| 결합 모델 P_joint | `LogisticRegression` | 같음 | `C=1.0`, `max_iter=2000` ([expviol.py:56](../../src/nursurp/v2/expviol.py#L56)) |
| 조기 경보 사다리 M0~M3 | `LogisticRegression` | 같음 | `max_iter=2000`, `class_weight="balanced"` ([61_ev_early_D.py:66](../../scripts/61_ev_early_D.py#L66)) |
| H3 대안 모델 | `HistGradientBoostingClassifier` | 부스팅, 트리를 차례로 추가 | 트리 수 `max_iter=300`, `learning_rate=0.1`, `random_state=0` ([59_ev_h1h3.py:60](../../scripts/59_ev_h1h3.py#L60)) |
| 시간 축 운동 모델 | `numpy.linalg.lstsq` | 최소제곱 닫힌 해 | 없음 |

논문에 적을 학습 설정:

- 모델과 solver: L2 규제 다항 로지스틱 회귀, lbfgs, 최대 반복 2000
- 규제 C: 단서 모델은 후보 그리드에서 교차 검증으로 선택, 결합 모델은 1.0 고정
- 교차 적합: 5-fold (결합 모델 안의 단서 확률은 학습 부분 안에서 다시 3-fold)
- 부스팅(H3 대안): 트리 300개, 학습률 0.1
- 불확실성: 로그 단위 부트스트랩 200회
- 재현성: 로지스틱 회귀는 볼록 문제라 같은 데이터면 같은 해로 수렴한다. 부트스트랩(56·60·61·64)과 부스팅(59)은 seed 0으로 고정했다.
- 인지 모사 잡음(P4c)은 샘플마다 `zlib.crc32(sample_id)`로 seed를 만든다([62_ev_perception.py:61](../../scripts/62_ev_perception.py#L61)). 처음에는 파이썬 내장 `hash()`를 써서 실행마다 수치가 달라졌는데, 2026-12-17에 고정 hash로 고치고 `PYTHONHASHSEED`를 바꿔 두 번 실행해 결과가 같음을 확인했다(이전 수치와 차이 최대 0.4%p, 결론 불변).
