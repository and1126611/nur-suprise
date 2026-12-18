# 계산 방법 (최신) — 코드 흐름: 롱테일 지도 + 기대 위반 · 시간 축

대시보드 "Surprise 계산 방법 → 코드 흐름 (최신: 롱테일 지도 + 기대 위반 · 시간 축)" 탭과 같은 내용이다. 원본 [configs/surprise_method_latest.yaml](../../configs/surprise_method_latest.yaml) (2026-12-17).
같은 계산을 머신러닝 관점으로 본 설명은 [METHOD_ML.md](METHOD_ML.md), 단계별 스크립트와 실행 방법은 [CODE_GUIDE.md](CODE_GUIDE.md)를 본다.

## 개요

최신 Surprise 계산은 v1의 두 확률 모델(맥락 P_prior, 단서 P_cue) 위에 세 층을 더한 것이다. ① 두 모델을 다시 섞는 결합 모델 P_joint로 '맥락 항·단서 항·결합 항' 세 축을 만들고(롱테일 지도), ② 결합 모델이 실제 행동을 얼마나 못 맞혔는지를 기대 위반 V로 재며 어느 단서가 배신했는지(B_k)·결과 전 갈등(D)으로 분해하고(기대 위반 축), ③ 0.5초 단위 궤적 우도로 위반이 언제·얼마나 급하게 왔는지(s_t·A·τ)를 잰다(시간 축). 마지막으로 같은 예산에서 숨긴 사건을 얼마나 찾는지로 가치를 검증한다.

**흐름**

```
클립 → ① 샘플(v1) → ② P_prior · P_cue (OOF, v1 캐시) → ③ 결합 모델 P_joint (OOF) → ④ 세 축 점수(사후 −log P(y), 실시간 KL·엔트로피) → ⑤ 롱테일 지도(축별 분위·영역·벡터·꼬리 의존) → ⑥ 기대 위반 V_L0·V_L1·클래스 초과·D·B_k(Shapley) → ⑦ 시간 축 s_t·A·τ (0.5 s 구간) → ⑧ 채점표(트랙 쿼리 12종) · 같은 예산 재현율 · eval3 동결 적용
```

v1 캐시를 그대로 입력으로 쓴다: 샘플 4b6d07f307, 사전확률 8ab09afbe7, 단서 49464a1d72. 결과: 롱테일 지도 data/runs/surprise_v2/longtail/, 기대 위반·시간 축 data/runs/expviol/, eval3 data/runs/eval3/(1회 잠금). 설정: configs/surprise_v2.yaml longtail_map, configs/expviol.yaml.

## 코드 흐름 (8단계)

### ① 입력: v1 샘플과 두 모델의 OOF 확률

코드: [build_clip_samples](../../src/nursurp/samples.py#L96) (`src/nursurp/samples.py:96`) · [PriorTable.predict_proba](../../src/nursurp/prior/table.py#L40) (`src/nursurp/prior/table.py:40`) · [CueModel.fit](../../src/nursurp/cue/model.py#L67) (`src/nursurp/cue/model.py:67`) · [crossfit](../../src/nursurp/crossfit.py#L73) (`src/nursurp/crossfit.py:73`)

- 샘플 = (객체, 시점 t0), 라벨 y = 다음 3초 행동(차량 STOP·KEEP·TURN_L·TURN_R / 보행자 STOP·KEEP·TURN·CROSS_START).
- `pp_0..3` = P_prior(y | 맥락): 맥락 칸 빈도 + 계층 축소. `pc_0..3` = P_cue(y | 움직임 단서): 다항 로지스틱.
- 둘 다 로그 단위 5-fold 교차적합(OOF)이라, 어떤 샘플의 확률도 그 샘플을 본 모델이 만들지 않았다. 이후 모든 층은 이 확률과 `model_fold`를 그대로 쓴다.

### ② 결합 모델 P_joint: 두 기대를 다시 섞는다

코드: [joint_features](../../src/nursurp/v2/longtail.py#L26) (`src/nursurp/v2/longtail.py:26`) · [joint_oof](../../src/nursurp/v2/longtail.py#L42) (`src/nursurp/v2/longtail.py:42`) · [main](../../scripts/39_longtail_joint.py#L14) (`scripts/39_longtail_joint.py:14`) · [joint_proba](../../src/nursurp/v2/expviol.py#L62) (`src/nursurp/v2/expviol.py:62`)

```
X = [ log P_prior(4) , log P_cue(4) , log P_prior_j × log P_cue_k (16) ]   → 표준화 → 다항 로지스틱 (C = 1.0)
P_joint = 위 모델의 OOF 확률 (pj_0..3)      P_pool = 곱 항 없이 같은 모델 (pl_0..3)
```

- 롱테일 지도(`joint_oof`)는 v1 OOF 확률 두 개를 입력으로 같은 fold에서 다시 교차적합한다.
- 기대 위반 축(`joint_proba`)은 단서 부분집합마다 단서 모델부터 다시 학습한다. 학습 부분의 단서 확률은 내부 3-fold OOF로 만들어, 결합 모델이 과적합된 단서 확률을 보지 않게 한다.
- 곱 항 16개가 '맥락이 이러면 같은 단서도 다르게 읽는다'는 상호작용을 담는다. ι = NLL(P_joint) − NLL(P_pool)이 그 몫.

### ③ 세 축 점수 (사후 주 · 실시간 보조)

코드: [axes_table](../../src/nursurp/v2/longtail.py#L63) (`src/nursurp/v2/longtail.py:63`) · [nll](../../src/nursurp/v2/longtail.py#L59) (`src/nursurp/v2/longtail.py:59`)

| 열 | 식 | 의미 | 미래를 보나 |
|---|---|---|---|
| ctx_raw (맥락 항) | −log P_prior(y) | 맥락만 보면 실제 행동이 얼마나 뜻밖인가 | 예 |
| cue_raw (단서 항) | −log P_cue(y) | 움직임만 보면 얼마나 뜻밖인가 | 예 |
| joint_raw (결합 항) | −log P_joint(y) | 둘을 다 알아도 뜻밖인가 | 예 |
| iota | joint_raw − (−log P_pool(y)) | 상호작용 항의 기여 | 예 |
| on_ctx_raw | KL(P_cue ‖ P_prior) | 결과 전 맥락과 단서의 갈등 | 아니오 |
| on_cue_raw / on_joint_raw | H(P_cue) / H(P_joint) | 결과 전 예측 불확실성 | 아니오 |

모든 원값은 유형(차량·보행자) 안에서 백분위 `*_q`로 바꾼다. 원값 그대로면 클래스 수와 기저율이 다른 유형끼리 비교가 안 된다.

### ④ 롱테일 지도: 축별 영역 · 점수 벡터 · 꼬리 의존

코드: [base_regions](../../src/nursurp/v2/longtail.py#L85) (`src/nursurp/v2/longtail.py:85`) · [vector](../../scripts/40_longtail_map.py#L60) (`scripts/40_longtail_map.py:60`) · [cluster_features](../../scripts/40_longtail_map.py#L75) (`scripts/40_longtail_map.py:75`) · [choose_k](../../scripts/40_longtail_map.py#L82) (`scripts/40_longtail_map.py:82`) · [tail_dependence](../../src/nursurp/v2/longtail.py#L100) (`src/nursurp/v2/longtail.py:100`)

- 롱테일 = 축 분위 ≥ 0.95. 단계 95~99(강함) / 99+(극단). 기본 영역 = 단계 × 유형 × 실제 행동, 표본 < 200이면 단계를 합친다.
- 영역 점수 벡터(`vector`): 평균 놀람(nats), 희귀도 −log(비율), 세 축 분위·ι, 행동 구성, 두 모델 정답률, 도시·부분 비율. 위험 성분은 벡터에서 뺀다(순환 방지).
- 군집: 세 축 분위·ι·행동·유형·log 확률·도시로 KMeans. k는 실루엣 최대이면서 시드 간 ARI ≥ 0.8인 값.
- 관계도: 꼬리 의존 λ(q) = P(위험 상위 q | 축 상위 q) / P(위험 상위 q), q = 10·5·1%. 위험 점수는 지금 시점 rel_w(미래 안 봄). 구간은 로그 부트스트랩 300회.

후속 영역 맵(M1~M3, `src/nursurp/v2/regionmap.py`)은 이 지도를 실시간 맥락 KL × 단서 H 격자로 바꿔 칸별 위험 배율을 본 것이다. 결론은 'Surprise ≠ 위험'.

### ⑤ 기대 위반 축: V_L0 · V_L1 · 클래스 초과 · D

코드: [task](../../scripts/56_ev_bk.py#L46) (`scripts/56_ev_bk.py:46`) · [V_L0 · V_L1 · D](../../scripts/56_ev_bk.py#L96) (`scripts/56_ev_bk.py:96`) · [cls_mean · V_L1_excess](../../scripts/56_ev_bk.py#L101) (`scripts/56_ev_bk.py:101`) · [kl](../../src/nursurp/v2/expviol.py#L87) (`src/nursurp/v2/expviol.py:87`)

| 점수 | 식 | 의미 |
|---|---|---|
| V_L0 | −log P_joint∅(y), 단서 없이 사전확률만 | 맥락 기대 위반 |
| V_L1 | −log P_joint(y), 단서 5그룹 전부 | 맥락 + 단서 기대 위반 (주 점수의 원값) |
| V_L1_excess (주 점수) | V_L1 − 같은 (유형, 실제 행동)의 선택 부분 평균 | 드문 행동 클래스라서 높은 몫을 뺀 위반 |
| D (사전 충돌) | KL(P_joint ‖ P_prior) | 결과 전, 단서가 맥락 기대를 얼마나 뒤집었나 |

클래스 평균은 선택(select) 부분으로만 정하고 점검(check) 부분과 eval3에 그대로 쓴다. 사후 놀람 상위권의 53~82%가 드문 클래스였기 때문에 이 보정이 필요하다.

### ⑥ L2 배신 지수 B_k: 어느 단서가 배신했나

코드: [subsets](../../src/nursurp/v2/expviol.py#L23) (`src/nursurp/v2/expviol.py:23`) · [shapley](../../src/nursurp/v2/expviol.py#L27) (`src/nursurp/v2/expviol.py:27`) · [main](../../scripts/56_ev_bk.py#L58) (`scripts/56_ev_bk.py:58`)

```
단서 그룹 G = {속도, 종방향, 횡방향, 진행 방향, 물리 외삽}   (configs/expviol.yaml cue_groups)
부분집합 S ⊆ G 32개마다 결합 모델을 다시 학습 → v(S) = −log P_joint^S(y)
B_k = Σ_{S ⊆ G∖k} |S|!(|G|−|S|−1)!/|G|! · [ v(S ∪ k) − v(S) ]      (정확한 Shapley)
```

- Σ_k B_k = V_L1 − V_L0. 양수면 그 단서가 있어서 오히려 더 놀랐다(단서가 배신), 음수면 단서가 도왔다.
- 같은 32개 모델의 평균 NLL로 관문 1(H0: 예측기가 단서를 쓰는가)을 판정한다. 그룹 기여의 구간 하한 > 0.
- 64모델 × 2유형 × 5-fold = 320작업. BLAS 스레드 1, 작업자 10~11로 병렬.

### ⑦ 시간 축: s_t · A · τ (0.5초 구간)

코드: [work](../../scripts/58_ev_temporal.py#L39) (`scripts/58_ev_temporal.py:39`) · [fit_motion](../../src/nursurp/v2/expviol.py#L100) (`src/nursurp/v2/expviol.py:100`) · [surprise_t](../../src/nursurp/v2/expviol.py#L120) (`src/nursurp/v2/expviol.py:120`) · [entropy_t](../../src/nursurp/v2/expviol.py#L136) (`src/nursurp/v2/expviol.py:136`) · [abruptness](../../src/nursurp/v2/expviol.py#L131) (`src/nursurp/v2/expviol.py:131`)

```
구간 특징 x_t = [1, v, a, ω, v·ω] (과거만)      다음 0.5 s 이동 Y = (전방, 횡)
행동 k별 운동 원형: 평균 = x_t·coef_k, 분산 = c0 + c1·v (속도 비례, 최소제곱)
s_raw = −log Σ_k P_joint(k) · N(Y; 평균_k, 분산_k)
s_t = s_raw − Ĥ_t      (초과 놀람: 모델이 원래 예상한 놀람 크기를 뺌)
```

- s⁺ = max(0, s_t − 선택 부분 중앙값). 갑작스러움 A = max s⁺ / Σ s⁺ (샘플 창 안). 1에 가까우면 한 순간에 몰린 위반.
- 예고 시간 τ = 근접 반응 시점 − 처음 s_t가 선택 부분 95분위를 넘은 시점. 한 번만 튄 구간(앞뒤가 75분위 미만)은 잡음으로 표시.
- 속도 비례 분산과 초과 놀람은 첫 계산에서 놀람이 속도를 따라간 문제를 고친 것이다(결과 보기 전, decisions.csv).

### ⑧ 검증: 채점표 · 같은 예산 재현율 · eval3

코드: [vehicle_onsets](../../src/nursurp/v2/queries.py#L65) (`src/nursurp/v2/queries.py:65`) · [pedestrian_onsets](../../src/nursurp/v2/queries.py#L111) (`src/nursurp/v2/queries.py:111`) · [실험 A](../../scripts/60_ev_expA.py#L1) (`scripts/60_ev_expA.py:1`) · [frozen_models](../../scripts/64_ev_eval3.py#L116) (`scripts/64_ev_eval3.py:116`) · [score_samples](../../scripts/64_ev_eval3.py#L134) (`scripts/64_ev_eval3.py:134`) · [recall_at](../../scripts/64_ev_eval3.py#L160) (`scripts/64_ev_eval3.py:160`) · [maxrank](../../scripts/64_ev_eval3.py#L237) (`scripts/64_ev_eval3.py:237`)

- 채점표 = 트랙 위 프로그램 쿼리 12종(차량 8, 보행자 4). 숨긴 범주 4개(후진·경로 진입·급정지·급가속)는 빈도 규칙으로만 골랐다.
- 재현율@5%: 유형 안 순위 상위 5%에 사건 샘플이 하나라도 들면 그 사건을 찾은 것(사건 단위). 로그 부트스트랩 200회.
- max-rank 결합 = max(V_L1_excess 순위, 잔차 순위). eval3에서는 개발 세트로만 학습한 동결 모델을 한 번 적용했다(`eval3.done` 잠금).

### 코드로 본 최신판의 특징

- 세 축은 v1 캐시 위에 얹은 층이라 v1 점수(JS·사분면)는 바뀌지 않는다.
- 모든 점수는 OOF 확률에서 나온다. 클래스 평균·임계값·운동 원형은 선택 부분으로만 정한다.
- 사후 점수(−log P(y))는 결과를 보고, 실시간 점수(KL·엔트로피·D)는 결과 전 정보만 쓴다.
- 시간 축은 행동 클래스 분포(P_joint)를 0.5 s 궤적 우도로 연결해, 같은 행동 안의 짧은 이탈까지 잡는다.
- 사람 검토(H2·실험 B)는 이번 실험에서 쓰지 않는다. 결론은 데이터 기반 분석만으로 낸다.
