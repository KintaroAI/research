PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
BASE ?= $(ROOT)/exp_00064
SECOND ?= $(ROOT)/exp_00067
PLAIN ?= $(ROOT)/exp_00068
ORDERED ?= $(ROOT)/exp_00072
WINDOW ?= $(ROOT)/exp_00085
SHIFTS ?= $(ROOT)/exp_00087
OUT ?= $(ROOT)/exp_00090
INPUTS = --base "$(BASE)" --second "$(SECOND)" --plain "$(PLAIN)" --ordered "$(ORDERED)" --window "$(WINDOW)" --shifts "$(SHIFTS)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_personal_alarm
run page:
	$(PYTHON) -B ../dev/personal_alarm.py $@ $(INPUTS) --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_personal_alarm.py $(INPUTS) --out "$(OUT)"
