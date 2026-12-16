# Task 00196. Frozen CPU inference from the eight existing checkpoints.
DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00182
DEV := ../dev
CPU := env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 ./venv/bin/python -Bu
CORE := drift_forecast.py clip_eval.py clip_train.py latent_wm.py regular_wm.py wm_measures.py twins.py \
 world/__init__.py world/breakout_world.py world/watch_world.py world/circle_world.py \
 configs/W1_discs.json configs/W1_breakout.json tests/test_drift_forecast.py

.PHONY: test snapshot score discs court check report media archive
test:
	cd $(DEV) && $(CPU) -m pytest -p no:cacheprovider -q tests/test_drift_forecast*.py

snapshot:
	mkdir -p "$(OUT)/src"
	cp Makefile ../tasks/00196-drift.md "$(OUT)/src/"
	cd $(DEV) && cp --parents $(CORE) "$(OUT)/src/"
	cd "$(OUT)/src" && sha256sum Makefile 00196-drift.md $(CORE) > SHA256SCORE

score: discs court
discs court:
	cd $(DEV) && $(CPU) drift_forecast.py --world $@ --data "$(DATA)" --out "$(OUT)"

check:
	cd $(DEV) && $(CPU) drift_forecast_check.py --data "$(DATA)" --out "$(OUT)"

report:
	cd $(DEV) && $(CPU) drift_forecast_report.py --out "$(OUT)"

media:
	cd $(DEV) && $(CPU) drift_forecast_media.py --out "$(OUT)"

archive:
	cd "$(OUT)/src" && sha256sum -c SHA256SCORE
	cd $(DEV) && cp --parents drift_forecast_*.py tests/test_drift_forecast_*.py readme_images.py wm_video.py "$(OUT)/src/"
	cd "$(OUT)/src" && sha256sum Makefile 00196-drift.md *.py tests/*.py configs/*.json world/*.py > SHA256SUMS
