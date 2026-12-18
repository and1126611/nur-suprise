PY ?= python
CFG ?= configs/default.yaml
RUN ?= main
ARGS = --config $(CFG) --run $(RUN)

# ── 처음 받은 사람용 (docs/SETUP.md) ──────────────────────────
# make setup       : 패키지 · 이 저장소 · devkit 설치 (conda 환경을 먼저 활성화)
# make check       : 환경 · HF 접근 · 데이터 점검
# make data-main   : 개발 세트 3,000 클립 (비센서, 약 37 GB)
# make data-eval2  : eval2 1,200 클립 (약 15 GB)
# make data-eval3  : eval3 1,500 클립 (약 18 GB)
FETCH = caffeinate -i $(PY) scripts/01_fetch_subset.py
ifeq ($(shell uname),Linux)
FETCH = $(PY) scripts/01_fetch_subset.py
endif

.PHONY: setup check data-main data-eval2 data-eval3 data-all reproduce-dev
setup:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e . --no-deps
	bash scripts/setup_devkit.sh

check:
	$(PY) scripts/check_env.py

data-main:
	$(FETCH) --run fetch_main --set paths.raw_root=data/raw/nureasoning data.clip_list=manifests/main.txt

data-eval2:
	$(FETCH) --run fetch_eval2 --set paths.raw_root=data/raw/eval2 data.clip_list=manifests/eval2.txt

data-eval3:
	$(FETCH) --run fetch_eval3 --set paths.raw_root=data/raw/eval3 data.clip_list=manifests/eval3.txt

data-all: data-main data-eval2 data-eval3

# 개발 세트 기준 최종 연구(기대 위반 축) 재실행. 순서는 docs/SETUP.md 6절.
reproduce-dev:
	$(MAKE) day1 day2 day3 day4 RUN=main
	$(PY) scripts/30_v2_split.py
	$(PY) scripts/31_v2_miniloop_dev.py
	$(PY) scripts/32_v2_clipfeat.py
	$(PY) scripts/33_v2_baseline.py
	$(PY) scripts/38_surprise_risk.py
	$(PY) scripts/39_longtail_joint.py
	$(PY) scripts/40_longtail_map.py
	$(PY) scripts/41_risk_feats.py
	$(EV_ENV) $(PY) scripts/56_ev_bk.py --workers $(WORKERS)
	$(EV_ENV) $(PY) scripts/57_ev_queries.py --workers $(WORKERS)
	$(EV_ENV) $(PY) scripts/58_ev_temporal.py --workers $(WORKERS)
	$(EV_ENV) $(PY) scripts/59_ev_h1h3.py --workers $(WORKERS)
	$(PY) scripts/60_ev_expA.py
	$(PY) scripts/61_ev_early_D.py
	$(PY) scripts/62_ev_perception.py
	$(PY) scripts/66_ev_metrics.py

WORKERS ?= 8
EV_ENV = OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

.PHONY: test test-slow demo day1 day2 day3 day4 review eval odd dashboard dashboard-snapshot clean-cache clean-demo

test:
	$(PY) -m pytest

test-slow:
	$(PY) -m pytest -m slow

# 합성 데이터로 전체 리허설 (데이터 접근 전)
demo:
	$(PY) scripts/00c_make_synth.py --root data/raw/synth --n 120
	$(PY) scripts/02_build_samples.py --config configs/demo.yaml --run demo
	$(PY) scripts/03_spotcheck_labels.py --config configs/demo.yaml --run demo --n 3
	$(PY) scripts/04_prior.py --config configs/demo.yaml --run demo
	$(PY) scripts/05_cue.py --config configs/demo.yaml --run demo
	$(PY) scripts/06_score.py --config configs/demo.yaml --run demo
	$(PY) scripts/07_render_review.py --config configs/demo.yaml --run demo --k 5 --frame-step 4
	$(PY) scripts/08_eval.py --config configs/demo.yaml --run demo --keywords-only
	$(PY) scripts/09_odd.py --config configs/demo.yaml --run demo

day1:
	caffeinate -i $(PY) scripts/02_build_samples.py $(ARGS)
	$(PY) scripts/03_spotcheck_labels.py $(ARGS)

day2:
	$(PY) scripts/04_prior.py $(ARGS) --ablation

day3:
	$(PY) scripts/05_cue.py $(ARGS)

day4:
	$(PY) scripts/06_score.py $(ARGS)

review:
	$(PY) scripts/07_render_review.py $(ARGS)

eval:
	$(PY) scripts/08_eval.py $(ARGS)

odd:
	$(PY) scripts/09_odd.py $(ARGS)

dashboard:
	$(PY) scripts/dashboard.py --config $(CFG)

dashboard-snapshot:
	$(PY) scripts/dashboard.py --config $(CFG) --snapshot monitoring/dashboard_snapshot.html

clean-cache:
	rm -rf data/cache/*/

clean-demo:
	rm -rf data/raw/synth data/runs/demo
