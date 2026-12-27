PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
SOURCE ?= $(ROOT)/exp_00090
OUT ?= $(ROOT)/exp_00093
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_accumulated_error test_personal_alarm
run page:
	$(PYTHON) -B ../dev/accumulated_error.py $@ --source "$(SOURCE)" --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_accumulated_error.py --source "$(SOURCE)" --out "$(OUT)"
