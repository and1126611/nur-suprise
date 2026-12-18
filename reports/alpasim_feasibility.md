# AlpaSim 폐루프 평가 가능성 확인 (0단계)

작성: 2026-12-13. 확인한 버전: NVlabs/alpasim `cce331e` (2026-12-11). 공식 문서(README, DESIGN, TUTORIAL, PLUGIN_SYSTEM, DATA_PIPELINE, ONBOARDING, OPERATIONS, scene README)와 소스(runtime, driver, trafficsim, gRPC proto)를 읽었다. 직접 실행은 하지 않았다.

## 핵심 질문 네 가지

| 질문 | 답 | 근거 |
|---|---|---|
| Q1. 플래너가 다른 객체의 상태를 받을 수 있나 | **받을 수 있다 (옵션).** `runtime.send_vectorized_observation: true`로 켜면, 매 스텝 시뮬레이션 상태의 객체 궤적(과거 16스텝, 현재 시각 이후는 제외), 박스 크기, 정적 여부, 클래스, 차로 중심선, 도로 경계가 ego 기준 좌표로 플래너에 간다. 기본값은 꺼짐이다. | `src/runtime/alpasim_runtime/vectorized_observation.py`, `events/policy.py`, `wizard/configs/base_config.yaml:344` |
| Q2. 상대 객체가 ego에 반응하나 | **기본값은 반응하지 않는다.** `trafficsim: disabled`가 기본이라 ego가 아닌 객체는 로그를 재생한다. 반응형 옵션은 두 가지다. `track_idm`은 로그 경로를 유지하되 IDM으로 속도만 조절한다(CPU, 가중치 불필요). 다만 ego를 등속으로 예측한다. `catk`는 ego의 미래 자세를 조건으로 하는 학습 모델이다(GPU, 가중치 필요). | `wizard/configs/trafficsim/{disabled,track_idm,catk}.yaml`, `src/trafficsim/README.md` |
| Q3. 지도와 맥락 정보 | 차로 중심선과 도로 경계 폴리라인은 있다. 신호 상태, 횡단보도, 차로 연결은 플래너 입력에서 찾지 못했다. 평가 쪽에는 신호 위반·정지 표지 벌점이 있어서 신호 정보가 어딘가에 있을 수는 있다. 913개 장면 중 184개는 XODR 지도만 있다. | `egodriver.proto`, `src/eval/tests/test_scene_score.py`, `data/scenes/README.md` |
| Q4. 하드웨어 | Docker compose, CUDA 12.8 이상, NVIDIA 드라이버 R580 이상, NVIDIA Container Toolkit이 필요하다. 설치 예시는 Ubuntu 기준이다. 렌더러(NuRec)는 GPU가 필요하다. Alpamayo 드라이버는 VRAM 약 40 GB를 쓴다. `manual` 드라이버는 CPU만으로 돈다. `renderer.skip` 옵션이 있지만 카메라 없이 전체 루프가 도는지는 확인하지 못했다. | `docs/ONBOARDING.md`, `docs/TUTORIAL.md`, `wizard/configs/driver/manual.yaml`, `base_config.yaml:314-318` |

## 그 밖에 확인한 것

- **장면:** NVIDIA PhysicalAI-AV 데이터셋의 NuRec 재구성(USDZ)을 쓴다. 권장 세트 `public_2601`은 913개 클립(각 20초)이다. 도시와 지역 정보는 문서에서 찾지 못했다. nuReasoning 클립은 포함되지 않는다.
- **플래너 연결:** 두 가지 방법이 있다.
  - Python 플러그인: `BaseTrajectoryModel`을 상속하고 `alpasim.models` 진입점에 등록한다. 다만 `PredictionInput`에는 객체와 지도 정보가 없다. 드라이버 서비스는 vectorized observation을 세션에 저장하므로(`driver/main.py:927`), 모델까지 넘기는 부분은 고쳐야 한다.
  - gRPC 컨테이너: `EgodriverService`를 직접 구현한다.
- **출력:** rig 좌표계(x 앞, y 왼쪽)의 자세와 시각 목록이다. 출력 주기는 설정할 수 있다(VaVAM 2 Hz, 기본 10 Hz). 예측 길이는 문서에 없다.
- **지표:**
  - 책임 충돌(앞이나 옆 충돌), 후방 충돌, 도로 이탈, GT 궤적과의 최대 거리, 20초 중 실패 전까지 주행한 비율, 사고 사이 거리(km)
  - 책임 사고에는 신호 위반·정지 표지 벌점도 포함된다.
  - 종합 driving score 공식은 찾지 못했다.
- **라이선스:** 코드는 Apache 2.0이다. NuRec 데이터와 Alpamayo 가중치는 별도 동의가 필요하다.

## 이 연구에 주는 의미

1. **인지 문제는 피할 수 있다.** vectorized observation을 켜면 지금 플래너처럼 정답 객체 상태로 돌릴 수 있다. 개루프 실험과 조건이 같아서, Surprise 효과만 따로 볼 수 있다.
2. **반응형 교통은 직접 켜야 한다.** 기본값(로그 재생)으로 돌리면 개루프와 본질적으로 같다. 폐루프로 가는 이유가 없어진다.
   - `track_idm`: 쉽지만 반응이 제한적이다. 속도만 바꾸고, ego를 등속으로 예측한다.
   - `catk`: 진짜 반응형이지만 GPU와 가중치가 필요하다.
   - 주 평가는 catk로 하고, track_idm은 민감도 분석으로 두는 구성을 권한다.
3. **도메인 전이가 생긴다.** 사전확률과 단서 모델은 nuReasoning(라스베이거스, 피츠버그) 기준이다.
   - 사전확률의 맥락 특징 중 신호 상태와 구역 정보는 AlpaSim 플래너 입력에 없다. 그래서 그대로는 계산할 수 없다.
   - 선택지 1: 단서 모델만 쓴다(움직임 특징은 객체 궤적에서 계산 가능).
   - 선택지 2: 맥락을 "알 수 없음"으로 두고 사전확률의 상위 수준으로 내려간다.
   - 어느 쪽이든, PhysicalAI-AV 로그로 개루프 보정 점검을 먼저 해야 한다.
4. **GPU 환경이 필수다.** 렌더러를 끌 수 있는지 확인되기 전까지는 NVIDIA GPU(VRAM 24~48 GB 이상)가 있는 Linux 서버가 필요하다고 본다. catk도 GPU를 쓴다.

## 다음 단계 (1단계: 환경 구축)

1. GPU 서버에서 튜토리얼 실행: `driver=manual`(CPU), `trafficsim=track_idm`, 장면 몇 개
2. 같은 설정에 `runtime.send_vectorized_observation=true`를 켜고, 드라이버 로그에서 obstacles와 lane_lines가 들어오는지 확인
3. `renderer.skip=true`로 카메라 없이 루프가 도는지 확인. 되면 GPU 부담이 크게 준다.
4. `trafficsim=catk`의 가중치를 받는 방법과 GPU 요구 사항 확인
