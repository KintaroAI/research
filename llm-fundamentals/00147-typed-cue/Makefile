PYTHON ?= ../dev/venv/bin/python
OUT ?= $(HOME)/data/research/llm-fundamentals/exp_00147/001_typed_cue
export CUDA_DEVICE_ORDER := PCI_BUS_ID
export CUDA_VISIBLE_DEVICES ?= 0
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 2
.PHONY: test preflight audit-pilot run verify page
test:
	cd ../dev && $(abspath $(PYTHON)) -B -m unittest -v test_crossed typed_cue_test
preflight: test
	$(PYTHON) -Bu ../dev/typed_cue.py preflight "$(OUT)"
	$(MAKE) audit-pilot
audit-pilot:
	$(PYTHON) -Bu ../dev/typed_cue_verify.py --pilot "$(OUT)"
run:
	$(PYTHON) -Bu ../dev/typed_cue.py run "$(OUT)"
verify:
	$(PYTHON) -Bu ../dev/typed_cue_verify.py "$(OUT)"
page:
	$(PYTHON) -Bu ../dev/typed_cue_page.py "$(OUT)"
