# 설치와 재현 가이드

이 저장소를 받은 사람이 같은 데이터·같은 코드·같은 환경으로 연구를 이어 가기 위한 절차다.
Hugging Face 계정만 있으면 된다. GPU는 필요 없다.

| 단계 | 할 일 | 걸리는 시간 |
|---|---|---|
| 1 | Hugging Face 계정 · nuReasoning 접근 승인 · 토큰 | 승인 대기(수 시간~수 일) |
| 2 | 저장소 받기 · conda 환경 | 10분 |
| 3 | nuReasoning devkit 설치 | 5분 |
| 4 | 환경 점검 `make check` | 1분 |
| 5 | 데이터 받기 (비센서만, 약 70 GB) | 3~6시간 (회선에 따라) |
| 6 | 재현 실행 | 개발 세트 수 시간, eval3 약 1시간 |

---

## 0. 요구 사항

| 항목 | 권장 | 비고 |
|---|---|---|
| OS | macOS (Apple Silicon) 또는 Linux | 연구는 macOS arm64에서 실행. devkit 공식 지원은 Ubuntu 22.04 |
| Python | 3.14 (conda) | 코드는 3.11+에서 동작. 수치를 그대로 재현하려면 `environment.yml` 버전 |
| CPU · 메모리 | 8코어 이상 · 16 GB 이상 | 병렬 작업자 8~11개로 실행했다 |
| 디스크 | 여유 100 GB | 원본 70 GB + 캐시 2 GB + 실행 결과 1 GB |
| GPU | 불필요 | torch는 devkit import 때문에 CPU 판만 설치 |

---

## 1. Hugging Face 계정과 데이터셋 접근

nuReasoning은 **비공개(gated) 데이터셋**이다. 접근 승인이 있어야 내려받을 수 있다.

1. https://huggingface.co 에서 계정을 만든다.
2. https://huggingface.co/datasets/nureasoning/nuReasoning 에 들어가 **접근 요청(Request access)** 을 보낸다.
   이용 약관과 준수 요건에 동의해야 하며, 심사를 거쳐 승인된다(데이터는 단계적으로 공개된다).
3. 승인되면 https://huggingface.co/settings/tokens 에서 **Read 권한 토큰**을 만든다.
4. 로그인한다. 둘 중 하나를 쓴다.
   ```bash
   hf auth login                 # 토큰을 붙여 넣는다 (~/.cache/huggingface/token 에 저장)
   # 또는
   cp .env.example .env          # HF_TOKEN= 에 토큰을 적고
   set -a && source .env && set +a
   ```

> 데이터 원본은 라이선스상 이 저장소에 포함하지 않는다. 각자 승인을 받아 내려받는다.
> `.env` 는 `.gitignore` 에 들어 있어 커밋되지 않는다. 토큰을 코드나 설정 파일에 적지 않는다.

---

## 2. 저장소와 Python 환경

```bash
git clone <이 저장소 주소> nur-suprise
cd nur-suprise

conda env create -f environment.yml     # 이름: nur-surprise (Python 3.14 + requirements.txt)
conda activate nur-surprise
pip install -e . --no-deps              # src/nursurp 패키지 등록
```

conda 없이 venv를 쓸 때:

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

- `requirements.txt` 는 연구 결과를 만든 버전으로 고정돼 있다(numpy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0 등).
  로지스틱 회귀·부트스트랩 수치를 소수점까지 맞추려면 이 버전을 그대로 쓴다.
- Linux에서 torch를 CPU 판으로 받으려면 먼저
  `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` 를 실행한 뒤 위 명령을 실행한다.

---

## 3. nuReasoning devkit 설치

```bash
bash scripts/setup_devkit.sh
# 다른 위치에 두려면: NUREASONING_DEVKIT=~/src/nureasoning-devkit bash scripts/setup_devkit.sh
```

스크립트가 하는 일:

1. `https://github.com/nureasoning/nureasoning-devkit` 를 `../nureasoning-devkit` 에 클론한다.
2. 연구에 쓴 커밋 `890dac2575bb` (2026-11-03)로 체크아웃한다.
3. `pip install -e <devkit> --no-deps` 로 현재 환경에 설치한다.
4. `import nureasoning.planning.benchmark` 가 되는지 확인한다.

**왜 `--no-deps` 인가:** devkit의 `requirements.txt` 에는 VLA·추론 학습용 패키지(transformers, peft, CUDA 12.8 torch, openai 등)가 들어 있다.
이 연구는 devkit 중 두 부분만 쓴다.

| devkit 모듈 | 쓰는 곳 | 용도 |
|---|---|---|
| `nureasoning.common.pickle_io` | 데이터 로더 전반 | annotation·ego_state `.pkl` 이 devkit 클래스를 참조해서, 읽으려면 devkit이 있어야 한다 |
| `nureasoning.planning.benchmark` | `src/nursurp/planning/nps.py`, `src/nursurp/sim/score_nps.py` | NPS 채점(`evaluate_clip`), key frame 선택, 미래 객체 상태 |
| `nureasoning.planning.baselines` | `src/nursurp/planning/nps.py` | 등속 플래너 기준선 |

이 모듈들이 실제로 불러오는 패키지(numpy, scipy, shapely, matplotlib, tqdm, torch)는 모두 이 저장소의 `requirements.txt` 에 있다.

devkit 공식 문서: 저장소의 `docs/installation.md`, `docs/dataset_setup.md`.

---

## 4. 환경 점검

```bash
make check            # = python scripts/check_env.py
```

패키지 버전, devkit import, Hugging Face 로그인, 데이터셋 접근 권한, 로컬 데이터 클립 수를 차례로 확인한다.
`[실패]` 줄 아래에 해결 방법이 나온다. 데이터를 받기 전이면 데이터 세 줄은 `[경고]` 로 나오는 것이 정상이다.

---

## 5. 데이터 받기 (비센서만)

### 무엇을 받나

nuReasoning 클립 하나는 20초, 10 Hz, 201 프레임의 주행 구간이다. 클립마다 `.tar` 하나로 올라가 있다.
이 연구는 **카메라 8대 · LiDAR 를 쓰지 않는다.** 아래 다섯 묶음만 받는다.

| 파일 | 내용 |
|---|---|
| `metadata.json` | 도시 · 시나리오 유형 · 프레임 목록 |
| `map.pkl` | 클립 주변 HD 지도 |
| `ego_state/<timestamp>.pkl` | 자차 위치 · 속도 · 방향 |
| `annotations/<timestamp>.pkl` | 객체 주석(위치 · 크기 · 방향 · 속도) · 신호등 상태 |
| `reasoning/<timestamp>.json` | 공간 · 판단 · 반사실 추론 문장 |

devkit 공식 다운로더(`python -m nureasoning.dataset.download`)는 센서까지 모두 받아 클립당 용량이 수십 배 크다.
그래서 이 저장소의 `scripts/01_fetch_subset.py` 를 쓴다. tar의 비센서 파일이 끝부분에 몰려 있어서, HTTP Range 요청으로
**tar 끝부분만** 받는다(B1 방식, 클립당 수 초). 끝부분에 비센서가 다 없는 클립은 자동으로 전체 스트리밍(B2)으로 바꾼다.

### 연구에 쓴 클립 목록

연구에 쓴 클립은 `manifests/` 에 고정돼 있다. 데이터셋이 단계적으로 공개되므로, 같은 seed로 무작위 선택을 다시 하면
목록이 달라질 수 있다. 재현할 때는 반드시 목록 파일로 받는다.

| 목록 | 클립 수 | 용도 | 출처 | 받는 명령 | 용량 |
|---|---|---|---|---|---|
| `manifests/main.txt` | 3,000 | 개발 세트 (라스베이거스 · 피츠버그) | validation 1,000 + train part_1 1,000 + train part 4~10 피츠버그 1,000 | `make data-main` | 약 37 GB |
| `manifests/eval2.txt` | 1,200 | eval2 (플래너 확인) | train part 2~10, 개발 세트와 주행 겹침 0 | `make data-eval2` | 약 15 GB |
| `manifests/eval3.txt` | 1,500 | eval3 (기대 위반 사전 등록 확인, 라스베이거스) | train part 2~10, 개발 세트 · eval2와 주행 겹침 0 | `make data-eval3` | 약 18 GB |

```bash
make data-main        # 필수. 이후 모든 단계의 기반
make data-eval3       # 최종 연구의 확인 실험(64)을 다시 돌릴 때
make data-eval2       # 1부 플래너 확인(16)을 다시 돌릴 때
```

- 중단해도 다시 실행하면 이미 받은 클립은 건너뛴다.
- macOS에서는 잠자기를 막으려고 `caffeinate -i` 를 붙여 실행한다(Makefile이 자동 처리).
- 받은 로그: `data/runs/fetch_<이름>/fetch_log.jsonl`
- 직접 실행: `python scripts/01_fetch_subset.py --run fetch_eval3 --set paths.raw_root=data/raw/eval3 data.clip_list=manifests/eval3.txt`

받은 뒤 구조:

```
data/raw/nureasoning/data/<split>/part_<k>/<clip>/<clip>/
    metadata.json  map.pkl  ego_state/  annotations/  reasoning/
data/raw/eval2/...   data/raw/eval3/...   (같은 구조)
```

외장 SSD에 두려면 `data/raw/nureasoning` 을 심볼릭 링크로 연결한다.

---

## 6. 재현 실행

모든 스크립트는 저장소 루트에서 실행한다. 공통 옵션: `--config`, `--set key=value ...`, `--run <이름>` (결과 폴더 `data/runs/<이름>`).

### 6.1 데이터 없이 리허설

```bash
make test             # 단위 테스트 (합성 데이터, 약 20초)
make demo             # 합성 120 클립으로 02~09 전체 흐름 (약 2분)
```

### 6.2 개발 세트: 1부(Surprise) → 2부(기대 위반 축)

한 번에 실행: `make reproduce-dev WORKERS=8`. 단계별로 보면 아래 순서다.

| 순서 | 명령 | 만드는 것 |
|---|---|---|
| 1 | `make day1 day2 day3 day4 RUN=main` | 샘플 · 행동 라벨 · 맥락 항 P_prior · 단서 항 P_cue (교차 적합) · Surprise 점수. 캐시 `data/cache/{samples,prior,cue,score}/<키>/` |
| 2 | `python scripts/30_v2_split.py` | 개발 세트의 선택용 / 점검용 분할 |
| 3 | `python scripts/31_v2_miniloop_dev.py` | 미니 폐루프 개발 결과 (devkit NPS 사용) |
| 4 | `python scripts/32_v2_clipfeat.py` · `33_v2_baseline.py` | 클립 특징, `sample_table.parquet` |
| 5 | `python scripts/38_surprise_risk.py` · `39_longtail_joint.py` · `40_longtail_map.py` · `41_risk_feats.py` | 결합 모델 P_joint(OOF), 롱테일 지도, 위험 특징 |
| 6 | `python scripts/56_ev_bk.py --workers 8` | 기대 위반 점수(V_L1 초과) · 배신 지수 B_k · 사전 충돌 D |
| 7 | `python scripts/57_ev_queries.py --workers 8` | 숨긴 범주 사건 쿼리 12종 |
| 8 | `python scripts/58_ev_temporal.py --workers 8` | 시간 축 s_t · A · τ |
| 9 | `python scripts/59_ev_h1h3.py` · `60_ev_expA.py` · `61_ev_early_D.py` · `62_ev_perception.py` | H1 · H3, 실험 A(재현율@5%), 조기 경보, 인지 탓 분해 |
| 10 | `python scripts/66_ev_metrics.py` | 정확도 · 혼동 행렬 · 보정 |

- 6~9단계 전에 BLAS 스레드를 1로 고정한다. 안 하면 스레드 경쟁으로 6배 이상 느려진다.
  `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`
- 캐시 키는 설정 섹션의 해시다. `configs/default.yaml` 을 바꾸지 않으면 키가 연구 때와 같아진다
  (samples `4b6d07f307`, prior `8ab09afbe7`, cue `49464a1d72`). 2단계 이후 스크립트가 이 키를 직접 읽는다.
- 코드만 바꾼 경우에는 키가 바뀌지 않으므로 해당 캐시를 지우고 다시 돌린다(`make clean-cache`).
- 이 표는 연구 기록(`data/runs/surprise_v2/decisions.csv`)과 각 스크립트의 입출력을 바탕으로 정리한 순서다.
  처음부터 한 번에 이어 실행해 본 것은 아니다. 중간에 파일이 없다는 오류가 나면 해당 스크립트 맨 위 설명의 입력 항목을 확인한다.

### 6.3 eval3 확인 (사전 등록, 1회 실행)

```bash
make data-eval3
python scripts/02_build_samples.py --run eval3_samples --set paths.raw_root=data/raw/eval3
KEY=$(python -c "import json;print(json.load(open('data/runs/eval3_samples/meta.json'))['keys']['samples'])")
python scripts/64_ev_eval3.py --run eval3 --samples-key $KEY --workers 8
```

- `--samples-key` 는 02 단계가 만든 eval3 샘플 캐시 키다(연구 때는 `b063e20177`).

- `64_ev_eval3.py` 는 개발 세트로만 학습한 동결 모델로 eval3를 채점하고, 끝나면 `data/runs/eval3/eval3.done` 잠금을 남긴다.
  잠금이 있으면 다시 실행되지 않는다(사전 등록 원칙: 확인 실행은 한 번).
- 사전 등록 문서와 실행 전 코드 해시: `reports/prereg_eval3.md`, `reports/prereg_eval3/SHA256SUMS`.
  같은 결과를 얻으려면 이 해시와 코드가 같아야 한다(`shasum -a 256 -c reports/prereg_eval3/SHA256SUMS`).
- 연구 결과: 결합 − CTRV 재현율@5% **+8.8%p [+5.1, +13.7]** (`reports/expectation_violation_report.md`).

### 6.4 결과 보기

```bash
make dashboard        # http://127.0.0.1:8770/monitor — data/runs/ 산출물과 reports 문서를 읽어 보여 준다
```

화면과 탭 설명: [DASHBOARD.md](DASHBOARD.md). 문서 탭은 데이터 없이도 바로 보인다.

---

## 7. 연구를 이어 가려면

| 문서 | 내용 |
|---|---|
| `reports/SUMMARY.md` | 연구 전체 현황 |
| `reports/expectation_violation_report.md` | 최종 결과(2부, 기대 위반 축) |
| [CODE_GUIDE.md](ref/CODE_GUIDE.md) | 최종 연구(2부) 코드 설명 |
| [METHOD_CODE_FLOW.md](ref/METHOD_CODE_FLOW.md) · [METHOD_ML.md](ref/METHOD_ML.md) | 계산 방법(최신): 코드 흐름 · 머신러닝 관점 |
| `reports/core_summary.md` · `reports/core_glossary.md` | 핵심 요약 · 용어 |
| `reports/refav_external_validation_plan.md` | 다음 단계 1: Argoverse 2 + RefAV 외부 정답 확인 (설계만) |
| `reports/camera_pilot_plan.md` | 다음 단계 2: 카메라 30 클립 파일럿 (설계만, 센서 다운로드 필요) |
| `data/runs/surprise_v2/decisions.csv` | 사전 고정 · 결과 · 판단 기록 (날짜순) |

연구 규칙(이어 갈 때도 지킨다):
- 정의와 통과 기준은 결과를 보기 **전에** `decisions.csv` 에 적는다.
- 사전 등록 확인 실행은 한 번만 한다(잠금 파일).
- 사람 검토 결과는 이번 연구 결론에 반영하지 않았다. 검토 화면(`scripts/63·73·74_*.py`)과 판정 데이터는 저장소에 없다.

카메라를 쓰는 후속 연구는 센서가 필요하다. 그때는 devkit 공식 다운로더로 해당 클립만 받는다.

```bash
cd ../nureasoning-devkit
python -m nureasoning.dataset.download --local-dir ./dataset --splits validation --parts part_1
```

---

## 8. 문제 해결

| 증상 | 원인 · 해결 |
|---|---|
| `GatedRepoError` / `401` / `403` | 접근 승인 전이거나 로그인 안 됨. 1절 확인 후 `hf auth whoami` |
| `ModuleNotFoundError: nureasoning` | devkit 미설치. `bash scripts/setup_devkit.sh` |
| `.pkl` 을 읽을 때 `ModuleNotFoundError: nureasoning...` | 같은 원인. annotation pkl이 devkit 클래스를 참조한다 |
| `import nureasoning.planning.benchmark` 에서 torch 오류 | `pip install torch==2.15.0` (CPU 판으로 충분) |
| pandas 설치 실패 | pandas 3.x는 Python 3.11 이상 필요 |
| 병렬 단계가 매우 느림 | BLAS 스레드를 1로 고정 (6.2절) |
| macOS에서 multiprocessing 오류 | 스크립트를 저장소 루트에서 `python scripts/...` 로 실행 (spawn 방식, `__main__` 가드 필요) |
| 다운로드가 자주 끊김 | 다시 실행하면 이어서 받는다. `--set data.fetch_workers=4` 로 병렬 수를 줄인다 |
| `eval3.done 이 있다` | 확인 실행이 이미 끝났다는 뜻. 다시 보려면 결과 파일(`data/runs/eval3/`)을 읽는다 |
