PYTHON ?= ../dev/venv/bin/python
ROOT ?= $(HOME)/data/research/llm-fundamentals
PREFIX ?= $(ROOT)/exp_00064
NATURAL ?= $(ROOT)/exp_00068
SWAP ?= $(ROOT)/exp_00074
SHUFFLE ?= $(ROOT)/exp_00067
ORDERED ?= $(ROOT)/exp_00072
OUT ?= $(ROOT)/exp_00080
INPUTS = --prefix "$(PREFIX)" --natural "$(NATURAL)" --swap "$(SWAP)" --shuffle "$(SHUFFLE)" --ordered "$(ORDERED)"
export CUDA_VISIBLE_DEVICES :=
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
.PHONY: test run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_pair_alarm
run page:
	$(PYTHON) -B ../dev/pair_alarm.py $@ $(INPUTS) --out "$(OUT)"
verify:
	$(PYTHON) -B ../dev/verify_pair_alarm.py $(INPUTS) --out "$(OUT)"
