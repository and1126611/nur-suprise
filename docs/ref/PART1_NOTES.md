# 1부 운영 메모 (6일 로컬 실험)

1부(Surprise, 2026-12-11~) 시작 때 README에 적어 둔 운영 메모를 옮긴 문서다. 당시 기준이라 일부 경로 · 명령은 1부 전용이다.
지금 재현할 때는 [SETUP.md](../SETUP.md) 6절의 순서를 따른다. 캐시 키 규칙(아래 "캐시·재현성 규칙")은 2부에도 그대로 적용된다.

당시 설계: 맥락만 보는 **사전확률 테이블**과 과거 2초 동작만 보는 **단서 모델**의 JS divergence로 클립을 랭킹하고,
블라인드 검토 precision@50 으로 무작위 · 단서 NLL · 속도 분산 베이스라인과 비교한다. 설계서는 "nuReasoning 기대 위반(surprise) 점수 — 6일 로컬 실험 상세 설계" (Claude Docs).

## 데이터 없이 먼저 리허설 (합성 데이터)

```bash
make demo        # 합성 120클립 생성 → 02~07, 08(키워드만), 09 까지 실행 (약 2분)
```
결과는 `data/runs/demo/`. 합성 장면은 schema.yaml 기본 필드명으로 만들어지므로 실제 구조와 다를 수 있다.

## 일자별 실행 순서

| Day | 명령 | 게이트 |
|---|---|---|
| 0 | `hf auth login` → `python scripts/00_probe_repo.py --path data/validation/part_1 --b1-test 3` | 경우 A / B1 / B2 판정 (`reports/day0_probe.md`) |
| 0 | 클립 3개를 받아 `python scripts/00b_inspect_clip.py <clip1> <clip2> <clip3>` → **`configs/schema.yaml` 필드명 수정** → 재실행 | '스키마 기반 점검' 절이 오류 없이 출력 |
| 0 밤 | `caffeinate -i python scripts/01_fetch_subset.py --set data.fetch_mode=B1` | N ≥ 600 |
| 1 | `caffeinate -i python scripts/02_build_samples.py` → `python scripts/03_spotcheck_labels.py` → `python scripts/03b_review_spotcheck.py` (브라우저에서 y/n 판정) | track 연속률 ≥ 0.8, 클래스 ≥ 0.5%, 스팟 체크 17/20 |
| 2 | `python scripts/04_prior.py --ablation` | H1a: NLL(prior) < NLL(marginal), CI 상한 < 0 |
| 3 | `python scripts/05_cue.py` | H1b + ECE ≤ 0.05 |
| 4 | `python scripts/06_score.py` | 상위 클립이 주석 오류만으로 채워지지 않음 |
| 5 | `python scripts/07_render_review.py` → `data/runs/main/review.csv` 작성 → `python scripts/08_eval.py` | H2: P@50(JS) − 무작위 ≥ 0.20, − 단서 NLL ≥ 0.10 |
| 6 | `python scripts/09_odd.py` (도시 1개면 `--split-col ctx_tod`) | H4 (탐색적) |

모든 스크립트 공통 옵션: `--config`, `--set key=value ...`, `--run <이름>` (결과 폴더 `data/runs/<이름>`).
예) `python scripts/02_build_samples.py --set parallel.workers=6 data.n_clips_max=800`

## Day 0 에 고칠 곳은 `configs/schema.yaml` 하나

공개 문서에는 annotation·ego·map 의 필드명이 없다. 로더(`src/nursurp/io/loader.py`)는 schema.yaml 의 경로
(`"a.b.0.c"` 형식, dict 키·리스트 인덱스·객체 속성 모두 지원)로 값을 꺼내므로 코드를 고칠 필요가 없다.

| 미확인 항목 | 없을 때 동작 |
|---|---|
| track ID (`annotations.track_id: null`) | `io/tracking.py` 헝가리안 연결기 자동 사용 |
| 속도 (`vx`/`vy: null`) | Savitzky-Golay 평활 위치 차분 |
| heading (`yaw: null`) | 이동 방향 + 저속(0.5 m/s 미만) 구간은 직전 값 유지 |
| 좌표계 (`coords: ego`) | ego_state 자세로 전역 변환 |
| 방향지시등 (`blinker: null`) | 단서 특징에서 상수 열 → 자동 제거, reasoning 키워드로 보완 |
| connector 회전 방향 (`turn_type: null`) | 중심선 heading 변화로 L/R/S 추정 |
| 인접 차선 정보 (`left_neighbor: null`) | 기하로 인접 판정 (횡 2.5–5 m, heading 20° 이내) |
| location → 타임존 | `timezones:` 에 추가 (없으면 tod = `unk`) |

YAML 주의: `off`, `on`, `yes`, `no` 는 불리언으로 읽히므로 따옴표로 감싼다.

## 캐시·재현성 규칙

- 단계별 캐시 키 = 관련 설정 섹션의 해시 (`utils/cli.py: stage_keys`). 설정이 같으면 재계산하지 않는다.
  **코드만 바꾼 경우에는 키가 바뀌지 않으므로** 해당 단계 캐시를 지우고 다시 돌린다 (`make clean-cache`).
- 02 단계는 클립별 `parts/part-<clip>.parquet` 를 쓰고, 이미 있으면 건너뛴다 (중단 후 재실행 안전).
- 실행마다 `data/runs/<run>/config.yaml`, `meta.json`(git 커밋·캐시 키)을 남긴다.
- 맥 multiprocessing 은 spawn: 스크립트는 모두 `if __name__ == "__main__":` 가드, 작업자 1개 = 클립 1개, 작업자 BLAS 스레드 1.

## 설계서와의 차이 (구현 중 정한 것)

- 02 단계는 `samples.parquet` 한 표(ctx_*, cue_* 열 포함)와, 설계서 스키마대로 나눈 `context_features`·`cue_features` 를 함께 쓴다.
- 렌더(07)가 평가(08)보다 먼저 와야 해서 스크립트 번호를 `07_render_review`, `08_eval` 로 정했다.
- 기하 연산은 shapely 대신 numpy + 래스터 거리변환으로 구현했다 (인접 차선의 공유 변을 경계로 보지 않기 위해 주행가능영역을 합집합 래스터로 처리).
- 검토 렌더는 클립 전체 20초를 2배속 GIF + 궤적 요약 PNG 로 만들고, 점수가 지목한 agent·시점은 강조하지 않는다.
