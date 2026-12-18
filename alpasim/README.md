# AlpaSim GPU 서버 설치·점검 (1단계)

배경과 근거: [../reports/alpasim_feasibility.md](../reports/alpasim_feasibility.md). 이 스크립트들은 **아직 실제 GPU 서버에서 돌려 보지 않았다.** 문법 검사만 했고, 명령과 설정 키는 AlpaSim `cce331e`의 문서와 소스에서 가져왔다.

## 준비

- Linux(Ubuntu 권장) GPU 서버
- NVIDIA 드라이버 R580 이상, CUDA 12.8 이상
- Docker(sudo 없이 실행 가능), compose와 buildx 플러그인, NVIDIA Container Toolkit
- uv 0.9.17 이상, Rust(cargo), git, git lfs
- Hugging Face 토큰
  - `export HF_TOKEN=...`
  - [NuRec 데이터셋](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) 페이지에서 접근 요청을 해서 승인받아야 한다.

이 폴더(`alpasim/`)만 서버로 복사하면 된다. nur-suprise의 다른 코드나 데이터는 아직 필요 없다.

## 순서

```bash
# 0) 사전 점검: 아무것도 설치하지 않는다. 다만 GPU 확인용 CUDA 이미지는 내려받는다.
bash alpasim/00_preflight.sh

# 1) 설치: AlpaSim 을 cce331e 버전으로 받고, VaVAM 자산과 catk 가중치를 받는다.
ALPASIM_DIR=$HOME/alpasim bash alpasim/01_setup.sh

# 2) 점검 4가지: 장면 3개로 돌린다. 장면 수는 N_SCENES 로 바꾼다.
ALPASIM_DIR=$HOME/alpasim OUT=$HOME/alpasim_checks bash alpasim/02_checks.sh
#    일부만 돌리기: ... bash alpasim/02_checks.sh C1 C2
```

결과는 `$OUT/summary.txt`에 모이고, 점검마다 `$OUT/<점검>.log`와 `$OUT/<점검>/`(wizard 출력)이 생긴다.

## 점검 내용과 판정

| 점검 | 설정 | 확인할 것 | 연구에 주는 의미 |
|---|---|---|---|
| C1 기준 실행 | VaVAM, `trafficsim=track_idm` | 롤아웃이 완료되고 `aggregate/metrics_results.txt`가 생기는지 | 설치, 렌더링, 지표 파이프라인이 동작함 |
| C2 객체 정보 전달 | C1 + `runtime.simulation_config.send_vectorized_observation=true` | 드라이버 DEBUG 로그에 `obstacles=N`(N > 0), `lane_lines=M`이 나오는지 | 정답 객체 상태로 자체 플래너를 돌릴 수 있음 (인지 오류 없음) |
| C3 카메라 없이 | `runtime.endpoints.renderer.skip=true` | 실행되는지 | 실패해도 문제는 아니다. 기본 드라이버가 카메라를 요구하기 때문이다. 자체 플래너 플러그인을 만든 뒤 다시 확인한다 |
| C4 반응형 교통 | `trafficsim=catk` | 롤아웃 완료, 소요 시간, GPU 메모리 | 주 평가에 쓸 반응형 교통 모델이 동작함 |

## 끝나면 보내 줄 것

- `summary.txt`
- 실패한 점검의 `<점검>.log` 끝부분(100줄 정도)

이걸 보고 2단계를 진행한다. 2단계는 v2 플래너를 AlpaSim 드라이버 플러그인으로 감싸는 작업이다.

## 알려진 불확실성

- 기본 드라이버 VaVAM과 NuRec 렌더러를 함께 돌릴 때 VRAM이 얼마나 필요한지 문서에 없다. `topology=1gpu`의 GPU 요구 사항도 적혀 있지 않다.
- 913개 장면 전체의 디스크 크기는 문서에 없다.
- C2의 로그 문구는 `driver/main.py`의 DEBUG 로그를 기준으로 했다. 로그가 다른 파일에 쌓이면 `$OUT/C2_vectorized/txt-logs/`를 직접 확인한다.
