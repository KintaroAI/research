DATA ?= $(HOME)/data/research/visual-motor-agent
OUT ?= $(DATA)/exp_00185
CPU := env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 ./venv/bin/python -Bu
ARGS := --out "$(abspath $(OUT))" --data "$(DATA)"
JOBS := discs_s1 discs_s2 court_s1 court_s2
.PHONY: score $(JOBS) tables check media test
score: $(JOBS)
$(JOBS):
	@mkdir -p "$(OUT)"
	@cd ../dev && { $(CPU) memory_roll.py $(ARGS) --world $(firstword $(subst _s, ,$@)) --seed $(lastword $(subst _s, ,$@)) \
		>"$(OUT)/$@.log" 2>&1; rc=$$?; echo $$rc >"$(OUT)/$@.status"; exit $$rc; }
tables check media:
	cd ../dev && $(CPU) memory_roll_report.py $@ $(ARGS)
test:
	cd ../dev && $(CPU) -m pytest -q -p no:cacheprovider tests/test_memory_roll.py
