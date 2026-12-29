PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00155/001_order
PRIOR ?= $(HOME)/data/research/llm-fundamentals/exp_00150
DEADLINE ?= 0
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_crossed thin_cue_test cue_order_test
preflight: test
	$(PYTHON) -Bu ../dev/cue_order.py preflight "$(OUT)" "$(PRIOR)"
	$(PYTHON) -Bu ../dev/cue_order_verify.py "$(OUT)" --prior "$(PRIOR)"
run:
	$(PYTHON) -Bu ../dev/cue_order.py run "$(OUT)" --deadline "$(DEADLINE)"
verify:
	$(PYTHON) -Bu ../dev/cue_order_verify.py "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/cue_order_page.py "$(OUT)"
